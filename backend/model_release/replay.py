"""Shadow replays, fault injection for drills and the operator log (VG-04).

Two replay sources, both opt-in and both side-effect free for the shadow release:

* ``replay_cohort``: **offline**. A frozen landmark cohort (the authored fixture or the
  HaGRID held-out cases), both releases called back to back on every case. Labeled, so the
  report includes quality. Replay frame time is ``case index / replay_hz``.
* ``replay_staging``: **staging**. One staging session on a video, started like the API
  starts one (``PipelineManager.start``; the perceptor is ``build_staged_perceptor`` with a
  ``ShadowTap``). The active release drives the session; the shadow release only feeds the
  aggregator. The product's events go to an in-memory sink and are summarized, so a run with
  the shadow on can be compared with one with it off. Unlabeled: no quality.

``Injection`` adds a controlled fault (latency, every n-th call failing) to one release's
predict calls during a drill. It is applied by these replay helpers only; the server never
builds one.

The operator log (``<state-dir>/monitoring/operator-log.jsonl``) is append-only: a
``signal`` when a staging replay raises an alarm, an operator's ``decision`` about it. Reports
are saved beside it (``<state-dir>/monitoring/reports``). Rollback events cite the signal.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from backend.config import Settings
from backend.core.events import VGEvent
from backend.core.rules import RuleProfile
from backend.core.types import SourceType
from backend.hands.learned import GesturePrediction, Points
from backend.model_release import staging
from backend.model_release.cohort import Cohort
from backend.model_release.shadow import (
    REPORT_SCHEMA,
    MonitorPolicy,
    Predictor,
    ShadowAggregator,
    ShadowTap,
    Side,
    timed_predict,
)
from backend.model_release.spec import EvalSpec, canonical_digest, file_digest
from backend.model_release.state import Load, RefusedError
from backend.model_release.store import ArtifactError

MONITORING = "monitoring"
LOG_NAME = "operator-log.jsonl"
DECISIONS = ("rollback", "keep", "investigate")
Decision = Literal["rollback", "keep", "investigate"]
_FIXTURE_CASE = re.compile(r"^fx1-(?P<shape>.+)-(?P<side>left|right)-r(?P<rot>[+-]\d+)-(?P<aspect>\w+)$")


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- fault injection (drills only) -------------------------------------------------------


class InjectedFaultError(RuntimeError):
    """The fault a drill injects; its name is what the report's error kinds show."""


@dataclass(frozen=True)
class Injection:
    """A controlled fault on one release's predict calls: ``latency_ms`` added to every call,
    and every ``error_every``-th call failing (0: none)."""

    ref: str
    latency_ms: float = 0.0
    error_every: int = 0

    def __post_init__(self) -> None:
        if self.latency_ms < 0 or self.error_every < 0:
            raise ValueError("latency_ms and error_every must not be negative")

    @classmethod
    def parse(cls, text: str) -> Injection:
        """``REF:latency_ms=25,error_every=4`` (either key may be left out)."""
        ref, sep, rest = text.partition(":")
        if not sep or not ref:
            raise ValueError(f"expected REF:latency_ms=..,error_every=.., got {text!r}")
        values: dict[str, str] = {}
        for item in filter(None, rest.split(",")):
            key, eq, value = item.partition("=")
            if not eq or key not in ("latency_ms", "error_every"):
                raise ValueError(f"unknown injection setting {item!r}")
            values[key] = value
        return cls(ref, float(values.get("latency_ms", 0)), int(values.get("error_every", 0)))

    def describe(self) -> dict[str, object]:
        rate = 1 / self.error_every if self.error_every else 0.0
        return {
            "ref": self.ref,
            "latency_ms": self.latency_ms,
            "error_every": self.error_every,
            "expected_error_rate": round(rate, 4),
        }


class InjectedFault:
    def __init__(
        self, inner: Predictor, injection: Injection, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        self.inner = inner
        self.injection = injection
        self.calls = 0
        self._sleep = sleep

    def predict(self, landmarks: Points, aspect: float) -> GesturePrediction:
        self.calls += 1
        if self.injection.latency_ms:
            self._sleep(self.injection.latency_ms / 1000)
        every = self.injection.error_every
        if every and self.calls % every == 0:
            raise InjectedFaultError(f"injected failure on call {self.calls}")
        return self.inner.predict(landmarks, aspect)


def maybe_inject(model: Predictor, ref: str | None, injection: Injection | None) -> Predictor:
    return InjectedFault(model, injection) if injection is not None and injection.ref == ref else model


# --- reports ------------------------------------------------------------------------------


def identity(store_ref: str, manifest_sha256: str, artifact_sha256: str) -> dict[str, str]:
    return {"ref": store_ref, "manifest_sha256": manifest_sha256, "artifact_sha256": artifact_sha256}


def build_report(
    aggregator: ShadowAggregator,
    *,
    mode: Literal["offline", "staging"],
    evidence_label: str,
    replay: dict[str, Any],
    active: dict[str, str],
    shadow: dict[str, str] | None,
    injection: Injection | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    policy = aggregator.policy
    body: dict[str, Any] = {
        "schema_id": REPORT_SCHEMA,
        "created_utc": utc_now(),
        "mode": mode,
        "evidence_label": evidence_label,
        "replay": replay,
        "clocks": {
            "windows": "replay frame time (seconds from the first prediction)",
            "latency": "monotonic perf_counter_ns per predict call, reported in microseconds",
            "created_utc": "UTC wall clock, operator records only",
        },
        "policy": {**policy.ref(), "thresholds": policy.thresholds()},
        "active": active,
        "shadow": shadow,
        "injected": injection.describe() if injection is not None else None,
        **aggregator.report(),
    }
    if extra:
        body |= extra
    return body


# --- offline cohort replay ------------------------------------------------------------------


def case_tags(cohort: Cohort, index: int) -> dict[str, str]:
    """Named slices the cohort really has: the label always; side, rotation and aspect for the
    authored fixture (from its case ids). HaGRID has no condition metadata (eval spec r1)."""
    tags = {"label": cohort.labels[index].value}
    if cohort.mode == "fixture":
        match = _FIXTURE_CASE.match(cohort.case_ids[index])
        if match:
            tags |= {"side": match["side"], "rotation": f"{int(match['rot']):+d}", "aspect": match["aspect"]}
    return tags


def replay_cohort(
    cohort: Cohort,
    active: Predictor,
    shadow: Predictor | None,
    policy: MonitorPolicy,
    spec: EvalSpec,
    *,
    subject: Side,
    replay_hz: float = 10.0,
    repeat: int = 1,
    limit: int | None = None,
) -> ShadowAggregator:
    """Both releases on every case, in cohort order (``repeat`` passes, first ``limit`` cases)."""
    if replay_hz <= 0 or repeat < 1:
        raise ValueError("replay_hz must be positive and repeat at least 1")
    aggregator = ShadowAggregator(
        policy, shadow=shadow is not None, subject=subject, labels=spec.labels, critical=spec.critical
    )
    cases = range(min(len(cohort), limit) if limit is not None else len(cohort))
    tags = [case_tags(cohort, i) for i in cases]
    step = 0
    for _ in range(repeat):
        for i in cases:
            points, aspect = cohort.points[i], float(cohort.aspects[i])
            a = timed_predict(active, points, aspect)
            s = timed_predict(shadow, points, aspect) if shadow is not None else None
            aggregator.record(step / replay_hz, a, s, label=cohort.labels[i], tags=tags[i])
            step += 1
    return aggregator


# --- staging session replay --------------------------------------------------------------


class Collected:
    """In-memory event sink: a replay writes no session data."""

    def __init__(self) -> None:
        self.events: list[VGEvent] = []

    def emit(self, event: VGEvent) -> None:
        self.events.append(event)


# Fields that differ between two runs of the same input by construction (ids, wall clock).
VOLATILE = frozenset({"session_id", "timestamp", "event_id", "episode_id", "started_at", "ended_at"})
# The object detector's float outputs in the overlay (box corners, confidences). OpenVINO on
# CPU does not always return the same floats for the same frame, with or without a shadow
# release (evidence/VG-04/detector-repro.log), so they are left out; labels and track ids stay.
DETECTOR_GEOMETRY = "overlay objects[].bbox/confidence and persons[].bbox"


def _overlay(body: dict[str, Any]) -> dict[str, Any]:
    body["objects"] = [{"label": o["label"], "track_id": o["track_id"]} for o in body["objects"]]
    body["persons"] = [{k: v for k, v in p.items() if k != "bbox"} for p in body["persons"]]
    return body


def product_stream(events: Iterable[VGEvent]) -> list[dict[str, Any]]:
    """What the session emitted for the product (persisted events, webhook and alert inputs,
    and the per-frame overlay with every hand's landmarks and gesture), minus volatile fields
    and the detector geometry (``DETECTOR_GEOMETRY``). Status events are excluded: they are
    pipeline telemetry on a wall-clock timer (fps, latency), not decisions."""
    out = []
    for event in events:
        if event.type == "status":
            continue
        body = {k: v for k, v in event.model_dump(mode="json").items() if k not in VOLATILE}
        out.append(_overlay(body) if event.type == "overlay" else body)
    return out


def detector_geometry(events: Iterable[VGEvent]) -> list[Any]:
    """The overlay floats ``product_stream`` leaves out, per frame (for the control digest)."""
    return [
        [e.sequence, [(o.bbox, o.confidence) for o in e.objects], [p.bbox for p in e.persons]]
        for e in events
        if e.type == "overlay"
    ]


def product_summary(events: Iterable[VGEvent]) -> dict[str, Any]:
    events = list(events)
    stream = product_stream(events)
    counts = Counter(str(e["type"]) for e in stream)
    gestures = Counter(
        str(hand["gesture"]) for e in stream if e["type"] == "overlay" for hand in e.get("hands", [])
    )
    anomalies = [
        {"frame_number": e["frame_number"], "flags": e["flags"], "level": e["level"]}
        for e in stream
        if e["type"] == "anomaly"
    ]
    return {
        "events": dict(sorted(counts.items())),
        "overlay_gestures": dict(sorted(gestures.items())),
        "anomalies": anomalies,
        "digest": canonical_digest(stream),
        "detector_geometry_digest": canonical_digest(detector_geometry(events)),
    }


@dataclass
class StagingRun:
    session_id: str
    frames: int
    error: str | None
    load: Load | None
    product: dict[str, Any]
    branch_failures: dict[str, int]
    report: dict[str, Any] | None
    tap_failures: int = 0
    notes: list[str] = field(default_factory=list)


def replay_staging(
    state_dir: Path,
    video: Path,
    settings: Settings,
    policy: MonitorPolicy,
    spec: EvalSpec,
    *,
    profile: RuleProfile,
    fps: float = 5.0,
    timeout: float = 600.0,
    shadow_ref: str | None = None,
    against_previous: bool = False,
    shadow_enabled: bool = True,
    injection: Injection | None = None,
) -> StagingRun:
    """One staging session on ``video``. With ``shadow_enabled`` the bound release is watched
    through a ``ShadowTap`` (with ``shadow_ref`` or the previous release as the shadow, or
    alone); without it the session runs the plain VG-03 path, for comparison. Raises
    ``ReleaseNotReadyError`` like the API, and ``RefusedError`` for an unusable shadow."""
    from backend.model_release.runtime import StagedPerceptor, build_staged_perceptor
    from backend.pipeline.manager import PipelineManager

    if shadow_ref is not None and against_previous:
        raise ValueError("give a shadow release or compare with the previous one, not both")
    state = staging.open_state(state_dir)
    pointer = state.pointer()
    ref = shadow_ref
    if against_previous:
        if pointer.previous_ref is None:
            raise RefusedError("there is no previous release to compare the active release with")
        ref = pointer.previous_ref
    shadow_model: Predictor | None = None
    shadow_id: dict[str, str] | None = None
    if shadow_enabled and ref is not None:
        try:
            manifest, model = staging.verify_release(state.store, ref, spec, state.namespace)
        except ArtifactError as exc:
            raise RefusedError(f"shadow release not usable: {exc}") from exc
        shadow_model = maybe_inject(model, ref, injection)
        shadow_id = identity(manifest.ref, manifest.digest, manifest.artifact.sha256)
    subject: Side = "shadow" if shadow_ref is not None else "active"
    aggregator = (
        ShadowAggregator(
            policy,
            shadow=shadow_model is not None,
            subject=subject,
            labels=spec.labels,
            critical=spec.critical,
        )
        if shadow_enabled
        else None
    )
    tap = ShadowTap(aggregator, shadow_model) if aggregator is not None else None
    bound: list[StagedPerceptor] = []

    def perceptor_factory(s: Settings) -> StagedPerceptor:
        perceptor = build_staged_perceptor(s, shadow=tap)
        perceptor.gestures.model = maybe_inject(perceptor.gestures.model, perceptor.release.ref, injection)
        bound.append(perceptor)
        return perceptor

    sink = Collected()
    staged = settings.model_copy(update={"release_staging_dir": state_dir})
    manager = PipelineManager(staged, sink, None, perceptor_factory=perceptor_factory)
    session_id = uuid4()
    runner = manager.start(session_id, SourceType.FILE, str(video), fps, profile)
    try:
        runner.join(timeout)
    finally:
        manager.shutdown()
    load = next(
        (x for x in reversed(staging.open_state(state_dir).loads()) if x.session_id == str(session_id)), None
    )
    perceptor = bound[0]
    report = None
    if aggregator is not None:
        release = perceptor.release
        report = build_report(
            aggregator,
            mode="staging",
            evidence_label=f"staging drill ({state.namespace})",
            replay={
                "kind": "video",
                "video_sha256": file_digest(video),
                "target_fps": fps,
                "frames": runner.stats.frames,
                "labeled": False,
                "profile": profile.name,
            },
            active=identity(release.ref, release.manifest_sha256, release.artifact_sha256)
            | {"generation": str(release.generation), "load_id": str(release.load_id)},
            shadow=shadow_id,
            injection=injection,
            extra={"tap_failures": tap.tap_failures if tap is not None else 0},
        )
    return StagingRun(
        session_id=str(session_id),
        frames=runner.stats.frames,
        error=runner.error,
        load=load,
        product=product_summary(sink.events),
        branch_failures=dict(perceptor.failures),
        report=report,
        tap_failures=tap.tap_failures if tap is not None else 0,
    )


# --- monitoring files and the operator log --------------------------------------------------


def monitoring_dir(state_dir: Path) -> Path:
    path = state_dir / MONITORING
    (path / "reports").mkdir(parents=True, exist_ok=True)
    return path


def save_report(state_dir: Path, name: str, report: dict[str, Any]) -> tuple[Path, str]:
    """Write the report as ``monitoring/reports/<name>.json``; returns the path and the file's
    SHA-256 (what a signal cites)."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"report name {name!r}: letters, digits, '.', '_' and '-' only")
    path = monitoring_dir(state_dir) / "reports" / f"{name}.json"
    data = (json.dumps(report, indent=1) + "\n").encode("utf-8")
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def operator_log(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / MONITORING / LOG_NAME
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(state_dir: Path, record: dict[str, Any]) -> dict[str, Any]:
    entries = operator_log(state_dir)
    record = {"record_id": len(entries) + 1, "created_utc": utc_now(), **record}
    with (monitoring_dir(state_dir) / LOG_NAME).open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def record_signal(
    state_dir: Path, report: dict[str, Any], report_file: Path, report_sha256: str
) -> dict[str, Any]:
    """An operator signal for an alarmed staging report: what fired, on which release."""
    health = report["health"]
    return _append(
        state_dir,
        {
            "kind": "signal",
            "status": health["status"],
            "reasons": health["reasons"],
            "alarm": health["alarm"],
            "subject": report["subject"],
            "active": report["active"]["ref"],
            "generation": report["active"].get("generation"),
            "shadow": report["shadow"]["ref"] if report["shadow"] else None,
            "injected": report["injected"] is not None,
            "report": report_file.name,
            "report_sha256": report_sha256,
        },
    )


def find_signal(state_dir: Path, signal_id: int) -> dict[str, Any]:
    for entry in operator_log(state_dir):
        if entry.get("kind") == "signal" and entry.get("record_id") == signal_id:
            return entry
    raise RefusedError(f"no operator signal #{signal_id} in this environment's operator log")


def record_decision(state_dir: Path, signal_id: int, decision: Decision, note: str) -> dict[str, Any]:
    signal = find_signal(state_dir, signal_id)
    return _append(
        state_dir,
        {
            "kind": "decision",
            "signal_id": signal_id,
            "decision": decision,
            "note": note,
            "signal_report_sha256": signal["report_sha256"],
        },
    )


def signal_citation(signal: dict[str, Any]) -> dict[str, Any]:
    """What a rollback event records about the signal it answers."""
    return {
        "signal_id": signal["record_id"],
        "report_sha256": signal["report_sha256"],
        "reasons": signal["reasons"],
        "signal_utc": signal["created_utc"],
    }
