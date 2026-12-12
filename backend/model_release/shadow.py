"""Shadow comparison and release health for the gesture model (VG-04).

A **shadow replay** runs two releases on the same hands: the **active** release (the one the
product path uses) and a **shadow** release (a candidate before activation, or the previous
release after one). Only the active release's predictions reach the session; the shadow
release's predictions go to a ``ShadowAggregator`` and nowhere else. ``ShadowTap`` is the only
object that sees both: it holds the aggregator and the shadow model, nothing that writes
session data, sends a webhook or raises an alert.

The aggregator keeps **bounded memory** whatever the replay length: counters, per-class
counts, fixed-size latency reservoirs, at most ``max_windows`` windows and ``max_slice_values``
values per slice. It never stores a landmark, an image, a case id or a subject.

Clocks, kept apart on purpose:

* **replay frame time** (a video frame's timestamp, or case index / replay rate for a landmark
  cohort) places a prediction in a window: pipeline semantics never use the wall clock;
* **monotonic** ``perf_counter_ns`` times each predict call (profiling only);
* **UTC** stamps operator records (``created_utc``), never a window.

Thresholds, window sizes and minimum sample counts are the pinned monitor policy
(``policies/monitor_v1.json``); ``docs/model-release/shadow-monitoring.md`` explains them.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter_ns
from typing import Any, Literal, Protocol

import structlog

from backend.core.types import HandGesture
from backend.hands.learned import GesturePrediction, Points, gesture_for
from backend.model_release.spec import canonical_digest

log = structlog.get_logger(__name__)

POLICIES = Path(__file__).resolve().parent / "policies"
POLICY_SCHEMA = "vg-monitor-policy/1"
REPORT_SCHEMA = "vg-shadow-report/1"
OTHER_VALUE = "(other)"  # slice values or error kinds beyond the memory bound

Side = Literal["active", "shadow"]
Health = Literal["healthy", "watch", "alarm", "insufficient_evidence"]
CheckStatus = Literal["ok", "breach", "insufficient_support", "n/a"]


class Predictor(Protocol):
    def predict(self, landmarks: Points, aspect: float) -> GesturePrediction: ...


# --- policy -------------------------------------------------------------------------------


@dataclass(frozen=True)
class MonitorPolicy:
    policy_id: str
    revision: int
    window_s: float
    min_window_samples: int
    min_total_samples: int
    alarm_after_windows: int
    max_error_rate: float
    max_disagreement: float
    max_abstention_increase: float
    latency_p95_ratio_max: float
    latency_p95_delta_min_ms: float
    min_slice_support: int
    latency_reservoir: int
    window_latency_reservoir: int
    max_windows: int
    max_slice_values: int
    max_error_kinds: int
    seed: int
    digest: str

    def ref(self) -> dict[str, object]:
        return {"policy_id": self.policy_id, "revision": self.revision, "digest": self.digest}

    def thresholds(self) -> dict[str, float | int]:
        return {
            "window_s": self.window_s,
            "min_window_samples": self.min_window_samples,
            "min_total_samples": self.min_total_samples,
            "alarm_after_windows": self.alarm_after_windows,
            "max_error_rate": self.max_error_rate,
            "max_disagreement": self.max_disagreement,
            "max_abstention_increase": self.max_abstention_increase,
            "latency_p95_ratio_max": self.latency_p95_ratio_max,
            "latency_p95_delta_min_ms": self.latency_p95_delta_min_ms,
            "min_slice_support": self.min_slice_support,
        }


def load_monitor_policy(path: Path | None = None) -> MonitorPolicy:
    raw: dict[str, Any] = json.loads((path or POLICIES / "monitor_v1.json").read_text(encoding="utf-8"))
    if raw.get("schema_id") != POLICY_SCHEMA:
        raise ValueError(f"not a {POLICY_SCHEMA} file")
    w, c, s, m = raw["windows"], raw["checks"], raw["slices"], raw["memory"]
    policy = MonitorPolicy(
        policy_id=str(raw["policy_id"]),
        revision=int(raw["revision"]),
        window_s=float(w["window_s"]),
        min_window_samples=int(w["min_window_samples"]),
        min_total_samples=int(w["min_total_samples"]),
        alarm_after_windows=int(w["alarm_after_windows"]),
        max_error_rate=float(c["max_error_rate"]),
        max_disagreement=float(c["max_disagreement"]),
        max_abstention_increase=float(c["max_abstention_increase"]),
        latency_p95_ratio_max=float(c["latency_p95_ratio_max"]),
        latency_p95_delta_min_ms=float(c["latency_p95_delta_min_ms"]),
        min_slice_support=int(s["min_support"]),
        latency_reservoir=int(m["latency_reservoir"]),
        window_latency_reservoir=int(m["window_latency_reservoir"]),
        max_windows=int(m["max_windows"]),
        max_slice_values=int(m["max_slice_values"]),
        max_error_kinds=int(m["max_error_kinds"]),
        seed=int(m["seed"]),
        digest=canonical_digest(raw),
    )
    sizes = (
        policy.min_window_samples,
        policy.min_total_samples,
        policy.alarm_after_windows,
        policy.latency_reservoir,
        policy.window_latency_reservoir,
        policy.max_windows,
        policy.max_slice_values,
        policy.max_error_kinds,
    )
    if policy.window_s <= 0 or min(sizes) < 1:
        raise ValueError("window_s and every count and memory bound must be positive")
    return policy


# --- one prediction -----------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    """One predict call: its gesture (None if the call failed), whether it abstained (the top
    class maps to a gesture but is below its threshold, as the evaluation counts it) and its
    monotonic duration."""

    gesture: HandGesture | None
    abstained: bool
    latency_ns: int
    error: str | None = None

    @classmethod
    def of(cls, prediction: GesturePrediction, latency_ns: int) -> Outcome:
        if not math.isfinite(prediction.confidence):
            return cls.failed("non_finite_output", latency_ns)
        abstained = (
            prediction.gesture == HandGesture.OTHER and gesture_for(prediction.name) != HandGesture.OTHER
        )
        return cls(prediction.gesture, abstained, latency_ns)

    @classmethod
    def failed(cls, error: str, latency_ns: int) -> Outcome:
        return cls(None, False, latency_ns, error)

    @property
    def ok(self) -> bool:
        return self.gesture is not None


def timed_predict(
    model: Predictor, landmarks: Points, aspect: float, clock: Callable[[], int] = perf_counter_ns
) -> Outcome:
    """Call ``model`` once; a failure becomes a failed Outcome, never an exception."""
    start = clock()
    try:
        prediction = model.predict(landmarks, aspect)
    except Exception as exc:  # any failure of the model under watch is data, not a crash
        return Outcome.failed(type(exc).__name__, clock() - start)
    return Outcome.of(prediction, clock() - start)


# --- bounded statistics -------------------------------------------------------------------


class Reservoir:
    """At most ``size`` values, a uniform random sample of all values offered (algorithm R)."""

    def __init__(self, size: int, rng: random.Random) -> None:
        self.size = size
        self.seen = 0
        self.values: list[float] = []
        self._rng = rng

    def add(self, value: float) -> None:
        self.seen += 1
        if len(self.values) < self.size:
            self.values.append(value)
            return
        slot = self._rng.randrange(self.seen)
        if slot < self.size:
            self.values[slot] = value

    def quantile(self, q: float) -> float | None:
        """Nearest-rank quantile of the retained values; None when there are none."""
        if not self.values:
            return None
        ordered = sorted(self.values)
        return ordered[max(0, math.ceil(q * len(ordered)) - 1)]

    def summary(self) -> dict[str, float | int | None]:
        return {
            "p50_us": _round(self.quantile(0.5)),
            "p95_us": _round(self.quantile(0.95)),
            "samples": self.seen,
            "retained": len(self.values),
        }


def _round(value: float | None, digits: int = 1) -> float | None:
    return None if value is None else round(value, digits)


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def _bounded_key(counter: Counter[str], key: str, limit: int) -> str:
    return key if key in counter or len(counter) < limit else OTHER_VALUE


class _Side:
    def __init__(self, latency_size: int, rng: random.Random, max_error_kinds: int) -> None:
        self.attempted = 0
        self.errors = 0
        self.abstained = 0
        self.mix: Counter[str] = Counter()
        self.error_kinds: Counter[str] = Counter()
        self.latency = Reservoir(latency_size, rng)
        self._max_error_kinds = max_error_kinds

    def add(self, outcome: Outcome) -> None:
        self.attempted += 1
        self.latency.add(outcome.latency_ns / 1000)
        if outcome.gesture is None:
            self.errors += 1
            kind = _bounded_key(self.error_kinds, outcome.error or "error", self._max_error_kinds)
            self.error_kinds[kind] += 1
            return
        self.mix[outcome.gesture.value] += 1
        self.abstained += outcome.abstained

    @property
    def predictions(self) -> int:
        return self.attempted - self.errors

    @property
    def error_rate(self) -> float | None:
        return _rate(self.errors, self.attempted)

    @property
    def abstention_rate(self) -> float | None:
        return _rate(self.abstained, self.predictions)

    def summary(self) -> dict[str, Any]:
        n = self.predictions
        return {
            "attempted": self.attempted,
            "errors": self.errors,
            "error_rate": self.error_rate,
            "error_kinds": dict(sorted(self.error_kinds.items())),
            "predictions": n,
            "abstained": self.abstained,
            "abstention_rate": self.abstention_rate,
            "fallback": 0,  # staging binds one release and never falls back (VG-03 F3)
            "output_mix": {k: {"count": v, "share": v / n} for k, v in sorted(self.mix.items())},
            "latency": self.latency.summary(),
        }


class _Window:
    def __init__(self, index: int, policy: MonitorPolicy, rng: random.Random, shadow: bool) -> None:
        self.index = index
        self.attempted = 0
        self.valid_pairs = 0
        self.disagreements = 0
        size, kinds = policy.window_latency_reservoir, policy.max_error_kinds
        self.active = _Side(size, rng, kinds)
        self.shadow = _Side(size, rng, kinds) if shadow else None


@dataclass
class _Slice:
    samples: int = 0
    valid_pairs: int = 0
    disagreements: int = 0
    labeled: int = 0
    active_correct: int = 0
    shadow_correct: int = 0


# --- checks -------------------------------------------------------------------------------


def _check(
    name: str,
    value: float | None,
    limit: float,
    denominator: int,
    policy: MonitorPolicy,
    *,
    breach: bool | None = None,
    detail: str = "",
) -> dict[str, Any]:
    status: CheckStatus
    if denominator < policy.min_window_samples or value is None:
        status = "insufficient_support"
    elif breach if breach is not None else value > limit:
        status = "breach"
    else:
        status = "ok"
    out: dict[str, Any] = {
        "check": name,
        "status": status,
        "value": None if value is None else round(value, 4),
        "limit": limit,
        "denominator": denominator,
    }
    if detail:
        out["detail"] = detail
    return out


def _checks(
    policy: MonitorPolicy,
    subject: Side,
    active: _Side,
    shadow: _Side | None,
    valid_pairs: int,
    disagreements: int,
) -> list[dict[str, Any]]:
    """The pinned checks over one set of counts (a window, or the whole replay)."""
    checks = [_check("active_error_rate", active.error_rate, policy.max_error_rate, active.attempted, policy)]
    if shadow is None:
        checks.append(
            {
                "check": "latency_p95",
                "status": "n/a",
                "value": None,
                "limit": policy.latency_p95_ratio_max,
                "denominator": active.attempted,
                "detail": "no reference release to compare with",
            }
        )
        return checks
    subj, ref = (shadow, active) if subject == "shadow" else (active, shadow)
    if subject == "shadow":
        checks.append(
            _check("shadow_error_rate", shadow.error_rate, policy.max_error_rate, shadow.attempted, policy)
        )
    checks.append(
        _check(
            "disagreement", _rate(disagreements, valid_pairs), policy.max_disagreement, valid_pairs, policy
        )
    )
    s_abst, r_abst = subj.abstention_rate, ref.abstention_rate
    checks.append(
        _check(
            "abstention_increase",
            None if s_abst is None or r_abst is None else s_abst - r_abst,
            policy.max_abstention_increase,
            min(subj.predictions, ref.predictions),
            policy,
        )
    )
    s_p95, r_p95 = subj.latency.quantile(0.95), ref.latency.quantile(0.95)
    ratio = None if s_p95 is None or not r_p95 else s_p95 / r_p95
    delta_ms = None if s_p95 is None or r_p95 is None else (s_p95 - r_p95) / 1000
    checks.append(
        _check(
            "latency_p95",
            ratio,
            policy.latency_p95_ratio_max,
            min(subj.attempted, ref.attempted),
            policy,
            breach=ratio is not None
            and delta_ms is not None
            and ratio > policy.latency_p95_ratio_max
            and delta_ms > policy.latency_p95_delta_min_ms,
            detail=f"subject/reference p95; also needs > {policy.latency_p95_delta_min_ms} ms above"
            + ("" if delta_ms is None else f" (delta {delta_ms:.2f} ms)"),
        )
    )
    return checks


def _status(checks: list[dict[str, Any]]) -> str:
    if any(c["status"] == "breach" for c in checks):
        return "breach"
    if any(c["status"] == "ok" for c in checks):
        return "ok"
    return "insufficient_support"


# --- the aggregator -----------------------------------------------------------------------


class ShadowAggregator:
    """Aggregate diagnostics of one replay: totals, consecutive windows of replay frame time,
    per-class output mix, latency, labeled quality and named slices, in bounded memory.

    ``subject`` is the release under watch: ``"shadow"`` (a candidate before activation) or
    ``"active"`` (a newly active release, compared with the previous one, or alone)."""

    def __init__(
        self,
        policy: MonitorPolicy,
        *,
        shadow: bool,
        subject: Side,
        labels: tuple[HandGesture, ...],
        critical: HandGesture,
    ) -> None:
        if subject == "shadow" and not shadow:
            raise ValueError("the shadow release can only be the subject when there is one")
        self.policy = policy
        self.has_shadow = shadow
        self.subject: Side = subject
        self.labels = labels
        self.critical = critical
        # Seeded for reproducible reservoirs; sampling latencies is not a security use.
        self._rng = random.Random(policy.seed)  # noqa: S311
        self._lock = Lock()
        kinds = policy.max_error_kinds
        self.active = _Side(policy.latency_reservoir, self._rng, kinds)
        self.shadow = _Side(policy.latency_reservoir, self._rng, kinds) if shadow else None
        self.attempted = 0
        self.valid_pairs = 0
        self.disagreements = 0
        self.missing: Counter[str] = Counter()
        self.paired_delta = Reservoir(policy.latency_reservoir, self._rng)
        self.labeled = 0
        self.confusion: dict[Side, Counter[tuple[str, str]]] = {"active": Counter(), "shadow": Counter()}
        self.slices: dict[str, dict[str, _Slice]] = {}
        self._t0: float | None = None
        self._t_last = 0.0
        self._window: _Window | None = None
        self.windows: list[dict[str, Any]] = []
        self.windows_evicted = 0
        self._streak = 0
        self._streak_from = 0
        self._streak_reasons: set[str] = set()
        self._last_closed: int | None = None
        self.alarm: dict[str, Any] | None = None
        self.breached_windows = 0
        self.supported_windows = 0

    # recording ---------------------------------------------------------------------------

    def record(
        self,
        t: float,
        active: Outcome,
        shadow: Outcome | None = None,
        *,
        label: HandGesture | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> None:
        """One hand: the active release's outcome and, with a shadow release, the shadow's on
        the same input. ``t`` is replay frame time in seconds."""
        if (shadow is not None) != self.has_shadow:
            raise ValueError("record a shadow outcome exactly when the replay has a shadow release")
        with self._lock:
            window = self._window_for(t)
            self.attempted += 1
            window.attempted += 1
            self.active.add(active)
            window.active.add(active)
            pair = shadow is not None and active.ok and shadow.ok
            disagree = False
            if shadow is not None:
                if self.shadow is None or window.shadow is None:
                    raise RuntimeError("shadow statistics missing for a shadow replay")
                self.shadow.add(shadow)
                window.shadow.add(shadow)
                if pair:
                    self.valid_pairs += 1
                    window.valid_pairs += 1
                    disagree = active.gesture != shadow.gesture
                    self.disagreements += disagree
                    window.disagreements += disagree
                    self.paired_delta.add((shadow.latency_ns - active.latency_ns) / 1000)
                else:
                    reason = (
                        "both_failed"
                        if not active.ok and not shadow.ok
                        else "active_failed"
                        if not active.ok
                        else "shadow_failed"
                    )
                    self.missing[reason] += 1
            if label is not None:
                self.labeled += 1
                self.confusion["active"][(label.value, _label_of(active))] += 1
                if shadow is not None:
                    self.confusion["shadow"][(label.value, _label_of(shadow))] += 1
            for key, value in (tags or {}).items():
                self._slice(key, value, active, shadow, label, pair, disagree)

    def _slice(
        self,
        key: str,
        value: str,
        active: Outcome,
        shadow: Outcome | None,
        label: HandGesture | None,
        pair: bool,
        disagree: bool,
    ) -> None:
        values = self.slices.setdefault(key, {})
        if value not in values and len(values) >= self.policy.max_slice_values:
            value = OTHER_VALUE
        stats = values.setdefault(value, _Slice())
        stats.samples += 1
        stats.valid_pairs += pair
        stats.disagreements += disagree
        if label is not None:
            stats.labeled += 1
            stats.active_correct += active.gesture == label
            stats.shadow_correct += shadow is not None and shadow.gesture == label

    def _window_for(self, t: float) -> _Window:
        if self._t0 is None:
            self._t0 = t
        t = max(t, self._t_last)  # frame time never runs backwards inside a replay
        self._t_last = t
        index = int((t - self._t0) // self.policy.window_s)
        window = self._window
        if window is None or index != window.index:
            if window is not None:
                self._close(window)
                # Windows with no prediction at all (no hand in view, or nothing replayed) are
                # reported as empty, insufficient windows, and they break a run of breaches.
                gap = range(window.index + 1, index)
                for empty in gap[-self.policy.max_windows :]:
                    self._close(_Window(empty, self.policy, self._rng, self.has_shadow))
            window = self._window = _Window(index, self.policy, self._rng, self.has_shadow)
        return window

    def _close(self, window: _Window) -> None:
        checks = _checks(
            self.policy, self.subject, window.active, window.shadow, window.valid_pairs, window.disagreements
        )
        status = _status(checks)
        breaches = sorted(c["check"] for c in checks if c["status"] == "breach")
        consecutive = self._last_closed is not None and window.index == self._last_closed + 1
        self._last_closed = window.index
        if status == "breach":
            self.breached_windows += 1
            if consecutive and self._streak:
                self._streak += 1
                self._streak_reasons |= set(breaches)
            else:
                self._streak, self._streak_from, self._streak_reasons = 1, window.index, set(breaches)
            if self.alarm is None and self._streak >= self.policy.alarm_after_windows:
                self.alarm = {
                    "from_window": self._streak_from,
                    "to_window": window.index,
                    "reasons": sorted(self._streak_reasons),
                    "raised_at_replay_s": round((window.index + 1) * self.policy.window_s, 3),
                }
        else:
            self._streak = 0
        if status != "insufficient_support":
            self.supported_windows += 1
        p95 = window.active.latency.quantile(0.95)
        s_p95 = window.shadow.latency.quantile(0.95) if window.shadow is not None else None
        self.windows.append(
            {
                "window": window.index,
                "start_s": round(window.index * self.policy.window_s, 3),
                "end_s": round((window.index + 1) * self.policy.window_s, 3),
                "attempted": window.attempted,
                "valid_pairs": window.valid_pairs if window.shadow is not None else None,
                "disagreement": _rate(window.disagreements, window.valid_pairs),
                "active_error_rate": window.active.error_rate,
                "shadow_error_rate": window.shadow.error_rate if window.shadow is not None else None,
                "active_p95_us": _round(p95),
                "shadow_p95_us": _round(s_p95),
                "status": status,
                "breaches": breaches,
            }
        )
        if len(self.windows) > self.policy.max_windows:
            self.windows.pop(0)
            self.windows_evicted += 1

    # reporting ---------------------------------------------------------------------------

    def report(self) -> dict[str, Any]:
        """Aggregate body of a shadow report. Closes the open window: call once, at the end."""
        with self._lock:
            if self._window is not None:
                self._close(self._window)
                self._window = None
            totals = self._totals()
            checks = _checks(
                self.policy, self.subject, self.active, self.shadow, self.valid_pairs, self.disagreements
            )
            return {
                "subject": self.subject,
                "totals": totals,
                "checks": checks,
                "windows": self.windows,
                "windows_evicted": self.windows_evicted,
                "quality": self._quality(),
                "slices": self._slices(),
                "health": self._health(checks, totals),
            }

    def _totals(self) -> dict[str, Any]:
        span = self._t_last - self._t0 if self._t0 is not None else 0.0
        samples = self.valid_pairs if self.has_shadow else self.attempted
        out: dict[str, Any] = {
            "attempted": self.attempted,
            "samples": samples,
            "sample_definition": "valid pairs" if self.has_shadow else "attempted active predictions",
            "replay_span_s": round(span, 3),
            "active": self.active.summary(),
        }
        if self.shadow is not None:
            a95, s95 = self.active.latency.quantile(0.95), self.shadow.latency.quantile(0.95)
            out |= {
                "valid_pairs": self.valid_pairs,
                "missing_pairs": dict(sorted(self.missing.items())),
                "disagreement": {
                    "count": self.disagreements,
                    "rate": _rate(self.disagreements, self.valid_pairs),
                    "denominator": self.valid_pairs,
                },
                "shadow": self.shadow.summary(),
                "latency_delta": {
                    "shadow_minus_active_paired_p50_us": _round(self.paired_delta.quantile(0.5)),
                    "shadow_minus_active_paired_p95_us": _round(self.paired_delta.quantile(0.95)),
                    "p95_ratio_shadow_over_active": None if s95 is None or not a95 else round(s95 / a95, 3),
                    "pairs": self.paired_delta.seen,
                },
            }
        return out

    def _health(self, checks: list[dict[str, Any]], totals: dict[str, Any]) -> dict[str, Any]:
        p = self.policy
        samples = int(totals["samples"])
        support = {
            "samples": samples,
            "min_total_samples": p.min_total_samples,
            "supported_windows": self.supported_windows,
            "breached_windows": self.breached_windows,
            "alarm_after_windows": p.alarm_after_windows,
        }
        status: Health
        reasons: list[str]
        if self.alarm is not None:
            status, reasons = "alarm", list(self.alarm["reasons"])
        elif samples < p.min_total_samples or self.supported_windows < p.alarm_after_windows:
            status = "insufficient_evidence"
            reasons = [
                f"{samples} samples (min {p.min_total_samples}),"
                f" {self.supported_windows} supported windows (min {p.alarm_after_windows})"
            ]
        elif self.breached_windows or any(c["status"] == "breach" for c in checks):
            status = "watch"
            reasons = sorted({c["check"] for c in checks if c["status"] == "breach"}) or [
                f"{self.breached_windows} breached window(s), not {p.alarm_after_windows} in a row"
            ]
        else:
            status, reasons = "healthy", []
        return {"status": status, "reasons": reasons, "alarm": self.alarm, "support": support}

    def _quality(self) -> dict[str, Any]:
        if self.attempted == 0 or self.labeled != self.attempted:
            reason = (
                "unlabeled replay: no quality is reported"
                if self.labeled == 0
                else f"partially labeled ({self.labeled} of {self.attempted}): no quality is reported"
            )
            return {"reported": False, "reason": reason}
        sides: list[Side] = ["active", "shadow"] if self.has_shadow else ["active"]
        return {
            "reported": True,
            "labeled": self.labeled,
            **{side: _metrics(self.confusion[side], self.labels, self.critical) for side in sides},
        }

    def _slices(self) -> dict[str, Any]:
        if not self.slices:
            return {"reported": False, "reason": "the replay carries no slice metadata"}
        out: dict[str, Any] = {"reported": True, "min_support": self.policy.min_slice_support}
        for key, values in sorted(self.slices.items()):
            out[key] = {
                value: {
                    "samples": s.samples,
                    "too_small": s.samples < self.policy.min_slice_support,
                    "disagreement": _rate(s.disagreements, s.valid_pairs) if self.has_shadow else None,
                    "active_accuracy": _rate(s.active_correct, s.labeled),
                    "shadow_accuracy": _rate(s.shadow_correct, s.labeled) if self.has_shadow else None,
                }
                for value, s in sorted(values.items())
            }
        return out


def _label_of(outcome: Outcome) -> str:
    return outcome.gesture.value if outcome.gesture is not None else "error"


def _metrics(
    confusion: Counter[tuple[str, str]], labels: tuple[HandGesture, ...], critical: HandGesture
) -> dict[str, Any]:
    """Per-label precision/recall/F1 from confusion counts, with the eval spec's definitions
    (``backend/model_release/metrics.py``): a failed call is a miss, never a prediction."""
    n = sum(confusion.values())
    per_label: dict[str, dict[str, float | int | None]] = {}
    for g in labels:
        tp = confusion[(g.value, g.value)]
        support = sum(v for (t, _), v in confusion.items() if t == g.value)
        predicted = sum(v for (_, p), v in confusion.items() if p == g.value)
        precision, recall = _rate(tp, predicted), _rate(tp, support)
        f1: float | None
        if support == 0:
            f1 = None
        elif not precision or not recall:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        per_label[g.value] = {
            "support": support,
            "predicted": predicted,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    scored = [v for v in per_label.values() if v["support"]]
    crit = per_label[critical.value]
    correct = sum(v for (t, p), v in confusion.items() if t == p)
    return {
        "accuracy": _rate(correct, n),
        "macro_f1": sum(float(v["f1"] or 0.0) for v in scored) / len(scored) if scored else None,
        "critical": {
            "label": critical.value,
            "precision": crit["precision"],
            "precision_denominator": crit["predicted"],
            "recall": crit["recall"],
            "recall_denominator": crit["support"],
        },
        "per_label": per_label,
    }


# --- the tap ------------------------------------------------------------------------------


class ShadowTap:
    """What a staging session's gesture boundary calls after each active prediction.

    It runs the shadow release (if any) on the same landmarks and records both outcomes in the
    aggregator. It returns nothing, holds no sink, repository, recorder or dispatcher, and
    swallows its own failures (counted in ``tap_failures``), so nothing it does can reach the
    session's output. ``frame_ts`` is set by the perceptor before each frame."""

    def __init__(self, aggregator: ShadowAggregator, shadow: Predictor | None = None) -> None:
        if (shadow is not None) != aggregator.has_shadow:
            raise ValueError("the aggregator and the tap disagree about the shadow release")
        self.aggregator = aggregator
        self.shadow = shadow
        self.frame_ts = 0.0
        self.tap_failures = 0

    def observe(
        self,
        landmarks: Points,
        aspect: float,
        active: GesturePrediction | None,
        active_ns: int,
        active_error: str | None = None,
    ) -> None:
        try:
            outcome = (
                Outcome.of(active, active_ns)
                if active is not None
                else Outcome.failed(active_error or "error", active_ns)
            )
            shadow = timed_predict(self.shadow, landmarks, aspect) if self.shadow is not None else None
            self.aggregator.record(self.frame_ts, outcome, shadow)
        except Exception:  # monitoring must never break the session it watches
            self.tap_failures += 1
            log.exception("shadow_tap_failed")
