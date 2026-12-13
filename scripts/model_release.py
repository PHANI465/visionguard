"""Gesture model release tooling: the frozen-spec baseline (VG-01), the release store,
paired evaluation and gate (VG-02), staging activation and rollback (VG-03), shadow replay,
health reports and the incident drill (VG-04).

    uv run python scripts/model_release.py make-fixture
    uv run python scripts/model_release.py baseline --mode fixture \\
        --arm learned=models/hand_gestures.npz --arm rules --timing --out report.json
    uv run python scripts/model_release.py baseline --mode heldout \\
        --arm learned=models/hand_gestures.npz --timing --out report.json

    uv run python scripts/model_release.py fixture-models --store models/releases
    uv run python scripts/model_release.py register --artifact models/hand_gestures.npz \\
        --model-id gesture-mlp --version p3-2026-12-06
    uv run python scripts/model_release.py evaluate --mode fixture \\
        --baseline gesture-fixture@baseline-1 --candidate gesture-fixture@candidate-pass-1 --out r.json
    uv run python scripts/model_release.py gate --result r.json

    S=data/staging/fixture   # one directory per staging environment; it git-ignores itself
    uv run python scripts/model_release.py fixture-models --store $S/releases
    uv run python scripts/model_release.py bootstrap --state-dir $S --namespace fixture-staging \\
        --release gesture-fixture@baseline-1 --operation-id boot-1
    uv run python scripts/model_release.py activate --state-dir $S --namespace fixture-staging \\
        --release gesture-fixture@candidate-pass-1 --evidence r.json --expected-generation 1 \\
        --operation-id act-1
    uv run python scripts/model_release.py rollback --state-dir $S --namespace fixture-staging \\
        --expected-generation 2 --operation-id rb-1
    uv run python scripts/model_release.py status --state-dir $S
    uv run python scripts/model_release.py probe-session --state-dir $S --video clip.mp4

    uv run python scripts/model_release.py shadow-replay --source fixture --state-dir $S \\
        --candidate gesture-fixture@candidate-pass-1
    uv run python scripts/model_release.py shadow-replay --source video --video clip.mp4 \\
        --state-dir $S --candidate gesture-fixture@candidate-degraded-1 --compare-disabled
    uv run python scripts/model_release.py ack --state-dir $S --signal 1 --decision rollback \\
        --note "persistent error-rate alarm after activation"
    uv run python scripts/model_release.py rollback ... --signal 1
    uv run python scripts/model_release.py make-clip --image victory.jpg:20 --blank 5 --out clip.mp4
    uv run python scripts/model_release.py drill --state-dir data/staging/vg04-drill --video clip.mp4

``--mode fixture`` scores the authored cohort in ``backend/model_release/fixtures`` (no data,
no camera). ``--mode heldout`` scores HaGRIDv2 test-subject hands from the landmark cache that
``scripts/train_gestures.py`` writes (``data/training/hagrid/landmarks.npz``). The rules arm
needs 3D world landmarks, so it runs on the fixture only. Staging mutations exit 0 when
applied (or already applied by the same operation), 4 when refused (nothing changed);
``probe-session`` exits 5 when the release cannot be bound. ``shadow-replay`` exits 0
healthy, 6 alarm, 7 insufficient evidence, 8 watch, 9 when the product output differs with the
shadow on and off. ``drill`` exits 0 when the incident was detected, rolled back and a new
session verified healthy on the previous release. See docs/model-release/.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from backend.config import ROOT_DIR, get_settings
from backend.core.events import VGEvent
from backend.core.rules import RuleProfile
from backend.model_release import staging
from backend.model_release.arms import Arm, LearnedArm, RulesArm
from backend.model_release.baseline import run_baseline
from backend.model_release.cohort import FIXTURE_V1, load_fixture, load_heldout, write_fixture
from backend.model_release.evaluate import evaluate_pair
from backend.model_release.fixture_models import MODEL_ID as FIXTURE_MODEL_ID
from backend.model_release.fixture_models import install_fixture_models
from backend.model_release.gate import decide, load_policy, reject_unscorable
from backend.model_release.replay import (
    DECISIONS,
    DETECTOR_GEOMETRY,
    Injection,
    StagingRun,
    build_report,
    find_signal,
    identity,
    maybe_inject,
    operator_log,
    record_decision,
    record_signal,
    replay_cohort,
    replay_staging,
    save_report,
    signal_citation,
)
from backend.model_release.schemas import EvaluationReport, GateDecision, Thresholds
from backend.model_release.shadow import MonitorPolicy, Predictor, Side, load_monitor_policy
from backend.model_release.spec import EvalSpec, load_spec
from backend.model_release.state import (
    NAMESPACES,
    Event,
    Load,
    RefusedError,
    ReleaseNotReadyError,
    ReleaseState,
    StateError,
    ignore_in_git,
)
from backend.model_release.store import ArtifactError, ReleaseStore, register_artifact

DEFAULT_CACHE = ROOT_DIR / "data" / "training" / "hagrid" / "landmarks.npz"
DEFAULT_STORE = ROOT_DIR / "models" / "releases"  # git-ignored with the rest of models/
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def blas() -> list[dict[str, Any]]:
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        return []
    keys = ("user_api", "internal_api", "version", "num_threads", "threading_layer")
    return [{k: info.get(k) for k in keys} for info in threadpool_info()]


def environment() -> dict[str, object]:
    return {
        "os": platform.platform(terse=True),
        "machine": platform.machine(),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": blas(),
        "thread_env": {k: os.environ.get(k) for k in THREAD_VARS},
    }


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],  # untracked files count: they may be the runner itself
        cwd=ROOT_DIR,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return out.stdout.strip() + ("+dirty" if dirty else "")


def key_value(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    return key, value


def parse_arm(text: str) -> Arm:
    """``rules`` or ``NAME=PATH`` for a learned artifact in the GestureModel format."""
    if text == "rules":
        return RulesArm()
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"--arm expects 'rules' or NAME=PATH, got {text!r}")
    file = Path(path)
    if not file.is_file():
        raise argparse.ArgumentTypeError(f"no artifact at {path}")
    return LearnedArm(file, name)


def num(value: float | None) -> str:
    """Three decimals, or n/a for an undefined metric (zero denominator). ASCII: Windows consoles."""
    return "n/a" if value is None else f"{value:.3f}"


def summary_lines(report: dict[str, Any]) -> list[str]:
    results, run = report["results"], report["run"]
    cohort = results["cohort"]
    lines = [
        f"evidence    {results['evidence_label']}",
        f"spec        {results['spec']['spec_id']} r{results['spec']['revision']}"
        f"  sha256 {results['spec']['digest'][:16]}",
        f"cohort      {cohort['cohort_id']}  {cohort['cases']} cases, {cohort['distinct_groups']} groups"
        f"  sha256 {cohort['digest'][:16]}",
        f"commit      {run['origin_commit']}",
        f"cpu         {run['environment'].get('cpu')}  python {run['environment'].get('python')}",
        "",
        f"{'arm':<10} {'identity':<18} {'acc':>6} {'macroF1':>8} {'critP/pred':<12} {'critR/true':<12}"
        f" {'abst':>6}",
    ]
    for arm in results["arms"]:
        m, ident = arm["metrics"], arm["identity"]
        crit = m["critical"]
        digest = ident.get("artifact_sha256") or ident.get("source_sha256")
        lines.append(
            f"{arm['name']:<10} {str(digest)[:16]:<18} {num(m['accuracy']):>6} {num(m['macro_f1']):>8}"
            f" {num(crit['precision'])}/{crit['precision_denominator']:<6}"
            f" {num(crit['recall'])}/{crit['recall_denominator']:<6} {num(m['abstention_rate']):>6}"
        )
    for name, t in run["timing"].items():
        lines.append(
            f"timing      {name}: p50 {t['p50']:.1f} us, p95 {t['p95']:.1f} us"
            f" ({t['samples']} samples = {t['cases']} cases x {t['repeats']}, {t['warmup_calls']} warm-up)"
        )
    lines.append(f"results     sha256 {report['results_sha256']}")
    return lines


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, indent=1) + "\n").encode("utf-8"))


def decision_lines(decision: GateDecision) -> list[str]:
    lines = [
        f"decision    {decision.decision.upper()}"
        + (f"  (authorizes {decision.authorizes})" if decision.authorizes else ""),
        f"baseline    {decision.baseline_ref}  manifest {str(decision.baseline_manifest_sha256)[:16]}",
        f"candidate   {decision.candidate_ref}  manifest {str(decision.candidate_manifest_sha256)[:16]}",
        f"mode        {decision.mode}  cohort {str(decision.cohort_digest)[:16]}"
        f"  policy {decision.policy_sha256[:16]}",
    ]
    for check in decision.checks:
        lines.append(f"  {check.status:<12} {check.check:<20} {check.detail}")
    lines.append(f"report      sha256 {decision.report_sha256}")
    return lines


EXIT = {"pass": 0, "fail": 2, "insufficient_evidence": 2, "rejected": 3}


def cmd_baseline(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    cohort = load_fixture(args.fixture) if args.mode == "fixture" else load_heldout(args.cache, spec)
    report = run_baseline(
        spec,
        cohort,
        args.arms,
        timing=args.timing,
        environment=environment(),
        origin_commit=git_commit(),
        created_utc=utc_now(),
    )
    write_json(args.out, report)
    print("\n".join(summary_lines(report)))
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    provenance = {"origin_commit": git_commit() or "unknown"}
    provenance.update(dict(args.provenance))
    try:
        manifest = register_artifact(
            ReleaseStore(args.store),
            args.artifact,
            args.model_id,
            args.version,
            spec,
            Thresholds(
                min_confidence=args.min_confidence, middle_finger_confidence=args.middle_finger_confidence
            ),
            test_only=args.test_only,
            provenance=provenance,
        )
    except ArtifactError as exc:
        print(f"refused: {exc}")
        return 3
    print(f"registered {manifest.ref}  artifact {manifest.artifact.sha256}  manifest {manifest.digest}")
    return 0


def cmd_fixture_models(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    try:
        manifests = install_fixture_models(ReleaseStore(args.store), spec, args.store / "work")
    except ArtifactError as exc:
        print(f"refused: {exc}")
        return 3
    for manifest in manifests.values():
        print(
            f"registered {manifest.ref:<36} artifact {manifest.artifact.sha256}  manifest {manifest.digest}"
        )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    spec, policy, store = load_spec(args.spec), load_policy(args.policy), ReleaseStore(args.store)
    report: EvaluationReport | None = None
    try:
        cohort = load_fixture(args.fixture) if args.mode == "fixture" else load_heldout(args.cache, spec)
        report = evaluate_pair(
            store,
            spec,
            policy,
            cohort,
            store.manifest(args.baseline),
            store.manifest(args.candidate),
            timing=args.timing,
            environment=environment(),
            origin_commit=git_commit(),
            created_utc=utc_now(),
        )
        decision = decide(report, policy, spec)
    except ArtifactError as exc:
        decision = reject_unscorable(str(exc), policy, spec, args.baseline, args.candidate)
    write_json(
        args.out,
        {
            "report": report.model_dump(mode="json") if report is not None else None,
            "decision": decision.model_dump(mode="json"),
        },
    )
    if report is not None:
        for arm in (report.baseline, report.candidate):
            m = arm.metrics
            print(
                f"{arm.role:<10}  {arm.manifest.ref:<36} acc {num(m['accuracy'])}"
                f" macroF1 {num(m['macro_f1'])}"
                f" critP {num(m['critical']['precision'])}/{m['critical']['precision_denominator']}"
                f" critR {num(m['critical']['recall'])}/{m['critical']['recall_denominator']}"
                f" failed {arm.failed_cases}"
            )
    print("\n".join(decision_lines(decision)))
    return EXIT[decision.decision]


def cmd_gate(args: argparse.Namespace) -> int:
    """Recompute the decision from a stored evaluation and compare it with the stored one."""
    stored = json.loads(args.result.read_text(encoding="utf-8"))
    spec, policy = load_spec(args.spec), load_policy(args.policy)
    saved = GateDecision.model_validate(stored["decision"])
    if stored["report"] is None:
        print(f"no report: the stored decision is {saved.decision} ({saved.checks[0].detail})")
        return EXIT[saved.decision]
    recomputed = decide(EvaluationReport.model_validate(stored["report"]), policy, spec)
    print("\n".join(decision_lines(recomputed)))
    same = recomputed == saved
    print(f"reconstructed decision {'matches' if same else 'DIFFERS FROM'} the stored decision")
    return EXIT[recomputed.decision] if same else 1


EXIT_REFUSED, EXIT_NOT_READY = 4, 5


def short(value: str | None, n: int = 16) -> str:
    return "-" if value is None else value[:n]


def event_lines(event: Event) -> list[str]:
    lines = [
        f"event       #{event.event_id} {event.action}  generation {event.generation_before} ->"
        f" {event.generation_after}  operation {event.operation_id}  {event.created_utc}",
        f"            {event.from_ref or '(empty)'} -> {event.to_ref}"
        f"  manifest {short(event.to_manifest_sha256)}",
    ]
    ev = event.evidence
    if event.action == "activate":
        lines.append(
            f"evidence    {ev['decision']} ({ev['mode']}), authorizes {ev['authorizes']}"
            f"  report {short(ev['report_sha256'])}  policy {short(ev['policy_sha256'])}"
            f"  file {short(ev['evidence_file_sha256'])}"
        )
    elif event.action == "rollback":
        lines.append(f"rolled back {ev['rolled_back']}  manifest {short(ev['rolled_back_manifest_sha256'])}")
        if "signal" in ev:
            sig = ev["signal"]
            lines.append(
                f"answers     operator signal #{sig['signal_id']} ({', '.join(sig['reasons'])})"
                f"  report {short(sig['report_sha256'])}"
            )
    else:
        lines.append(f"bootstrap   {ev['bootstrap']}")
    return lines


def load_line(load: Load) -> str:
    seen = load.observed
    observed = (
        f"observed {seen['class']} {seen['confidence']:.4f} ({seen['gesture']})"
        if seen is not None
        else "observed - (no hand prediction yet)"
    )
    detail = f"  {load.detail}" if load.status == "failed" else f"  {observed}"
    return (
        f"  load #{load.load_id}  session {short(load.session_id, 8)}  gen {load.generation}"
        f"  {load.ref or '(none)'}  {load.status}{detail}"
    )


def status_lines(state: ReleaseState, loads: int = 5) -> list[str]:
    meta, pointer = state.meta(), state.pointer()
    events, refusals = state.events(), state.refusals()
    lines = [
        f"namespace   {meta['namespace']}  ({meta['schema_id']})",
        f"generation  {pointer.generation}",
        f"active      {pointer.active_ref or '-'}  manifest {short(pointer.active_manifest_sha256)}",
        f"previous    {pointer.previous_ref or '-'}  manifest {short(pointer.previous_manifest_sha256)}",
    ]
    if events:
        first, *rest = event_lines(events[-1])
        lines += ["last event  " + first.removeprefix("event").lstrip(), *rest]
    lines.append(f"history     {len(events)} applied, {len(refusals)} refused")
    if refusals:
        r = refusals[-1]
        target = f" {r.target_ref}" if r.target_ref else ""
        lines.append(f"            last refusal #{r.refusal_id} {r.action}{target}: {r.reason}")
    recorded = state.loads()
    lines.append(
        f"sessions    {len(recorded)} loads (selected = active above; observed = what a session ran)"
    )
    lines += [load_line(load) for load in recorded[-loads:]]
    log = operator_log(state.directory)
    if log:
        signals = [e for e in log if e["kind"] == "signal"]
        decisions = [e for e in log if e["kind"] == "decision"]
        lines.append(f"monitoring  {len(signals)} operator signals, {len(decisions)} decisions")
        lines += [f"  {operator_line(entry)}" for entry in log[-loads:]]
    return lines


def operator_line(entry: dict[str, Any]) -> str:
    if entry["kind"] == "signal":
        return (
            f"signal   #{entry['record_id']} {entry['created_utc']}  {entry['status']}"
            f" ({', '.join(entry['reasons'])})  active {entry['active']} gen {entry['generation']}"
            f"  report {short(entry['report_sha256'])}" + ("  [injected fault]" if entry["injected"] else "")
        )
    return (
        f"decision #{entry['record_id']} {entry['created_utc']}  {entry['decision']} for signal"
        f" #{entry['signal_id']}: {entry['note']}"
    )


def cmd_status(args: argparse.Namespace) -> int:
    try:
        state = ReleaseState.open(args.state_dir)
    except StateError as exc:
        print(f"no state    {exc}")
        return EXIT_REFUSED
    if args.json:
        dump = {
            "meta": state.meta(),
            "pointer": asdict(state.pointer()),
            "events": [asdict(e) for e in state.events()],
            "refusals": [asdict(r) for r in state.refusals()],
            "loads": [asdict(load) for load in state.loads()],
        }
        print(json.dumps(dump, indent=1))
    else:
        print("\n".join(status_lines(state)))
    return 0


def report_transition(args: argparse.Namespace, run: Callable[[], tuple[Event, bool]]) -> int:
    try:
        event, repeated = run()
    except RefusedError as exc:
        print(f"refused     {exc}")
        try:
            pointer = ReleaseState.open(args.state_dir).pointer()
            print(f"unchanged   generation {pointer.generation}, active {pointer.active_ref or '-'}")
        except StateError:
            print("unchanged   no staging state exists")
        return EXIT_REFUSED
    if repeated:
        print(f"unchanged   operation {event.operation_id} was already applied; nothing changed")
    else:
        print(f"applied     {event.action}")
    print("\n".join(event_lines(event)))
    if not repeated:
        print("next        sessions already running keep the release they loaded;")
        print("            start a NEW session, then check its observed version with `status`")
    return 0


def cmd_bootstrap(args: argparse.Namespace) -> int:
    return report_transition(
        args, lambda: staging.bootstrap(args.state_dir, args.namespace, args.release, args.operation_id)
    )


def cmd_activate(args: argparse.Namespace) -> int:
    policy = load_policy(args.policy)
    return report_transition(
        args,
        lambda: staging.activate(
            args.state_dir,
            args.namespace,
            args.release,
            args.evidence,
            args.expected_generation,
            args.operation_id,
            policy=policy,
        ),
    )


def cmd_rollback(args: argparse.Namespace) -> int:
    cited = None
    if args.signal is not None:
        try:
            cited = signal_citation(find_signal(args.state_dir, args.signal))
        except RefusedError as exc:
            print(f"refused     {exc}")
            return EXIT_REFUSED
    return report_transition(
        args,
        lambda: staging.rollback(
            args.state_dir, args.namespace, args.expected_generation, args.operation_id, signal=cited
        ),
    )


class Collected:
    """In-memory event sink: the probe writes no session data."""

    def __init__(self) -> None:
        self.events: list[VGEvent] = []

    def emit(self, event: VGEvent) -> None:
        self.events.append(event)


def cmd_probe_session(args: argparse.Namespace) -> int:
    """Start one session the way the API does (PipelineManager.start with the default perceptor
    factory) on a video file, with staging release control on, and report what it loaded."""
    from backend.core.rules import RuleProfile
    from backend.core.types import SourceType
    from backend.pipeline.manager import PipelineManager

    settings = get_settings().model_copy(update={"release_staging_dir": args.state_dir})
    session_id = uuid4()
    manager = PipelineManager(settings, Collected())
    try:
        runner = manager.start(
            session_id,
            SourceType.FILE,
            str(args.video),
            args.fps,
            RuleProfile(name="release_probe", rules=[]),
        )
    except ReleaseNotReadyError as exc:
        print(f"not ready   {exc}")
        loads = (
            ReleaseState.open(args.state_dir).loads() if (args.state_dir / "state.sqlite3").is_file() else []
        )
        if loads and loads[-1].status == "failed":
            print(load_line(loads[-1]))
        return EXIT_NOT_READY
    try:
        runner.join(args.timeout)
    finally:
        manager.shutdown()
    load = next(
        (x for x in reversed(ReleaseState.open(args.state_dir).loads()) if x.session_id == str(session_id)),
        None,
    )
    print(f"session     {session_id}  frames {runner.stats.frames}  error {runner.error or '-'}")
    if load is None:
        print("load        none recorded for this session")
        return 1
    print(f"bound       {load.ref}  generation {load.generation}  manifest {short(load.manifest_sha256)}")
    print(f"artifact    {load.artifact_sha256}")
    print(load_line(load))
    return 0 if load.status == "loaded" else 1


# --- VG-04: shadow replay, health reports, operator log, drill ----------------------------

EXIT_HEALTH = {"healthy": 0, "alarm": 6, "insufficient_evidence": 7, "watch": 8}
EXIT_SIDE_EFFECT = 9


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def dur(us_value: float | None) -> str:
    """Microseconds, shown in us below 10 ms and in ms above."""
    if us_value is None:
        return "n/a"
    return f"{us_value:.0f}us" if abs(us_value) < 10_000 else f"{us_value / 1000:.1f}ms"


def side_line(name: str, side: dict[str, Any]) -> str:
    lat = side["latency"]
    mix = " ".join(f"{k}:{v['count']}" for k, v in side["output_mix"].items()) or "-"
    kinds = ",".join(f"{k}x{v}" for k, v in side["error_kinds"].items())
    return (
        f"{name:<11} errors {side['errors']}/{side['attempted']} ({pct(side['error_rate'])})"
        + (f" [{kinds}]" if kinds else "")
        + f"  abstained {side['abstained']}/{side['predictions']} ({pct(side['abstention_rate'])})"
        + f"  p50 {dur(lat['p50_us'])} p95 {dur(lat['p95_us'])} (n={lat['samples']})  mix {mix}"
    )


def _source_line(replay: dict[str, Any]) -> str:
    if replay["kind"] == "cohort":
        return f"cohort {replay['cohort_id']} ({replay['cases']} cases x {replay['repeat']})"
    return (
        f"video sha256 {short(replay['video_sha256'])}, {replay['frames']} frames,"
        f" profile {replay['profile']}"
    )


def _slice_lines(slices: dict[str, Any]) -> list[str]:
    if not slices["reported"]:
        return [f"slices      not reported: {slices['reason']}"]
    lines = []
    for key, values in slices.items():
        if key in ("reported", "min_support"):
            continue
        parts = []
        for value, v in values.items():
            acc = f" acc {num(v['active_accuracy'])}"
            if v["shadow_accuracy"] is not None:
                acc += f"/{num(v['shadow_accuracy'])}"
            dis = f" dis {pct(v['disagreement'])}" if v["disagreement"] is not None else ""
            parts.append(f"{value} n={v['samples']}{dis}{acc}{' (thin)' if v['too_small'] else ''}")
        lines.append(f"slice       {key}: " + "; ".join(parts))
    return lines


def _window_line(w: dict[str, Any]) -> str:
    paired = w["valid_pairs"] is not None
    pairs = f" pairs {w['valid_pairs']:>3} dis {pct(w['disagreement']):>6}" if paired else ""
    err_s = f" errS {pct(w['shadow_error_rate']):>6}" if paired else ""
    p95_s = f" p95S {dur(w['shadow_p95_us']):>7}" if paired else ""
    breaches = f" {','.join(w['breaches'])}" if w["breaches"] else ""
    return (
        f"  w{w['window']:02d} {w['start_s']:6.1f}-{w['end_s']:6.1f}s n {w['attempted']:>3}{pairs}"
        f" errA {pct(w['active_error_rate']):>6}{err_s} p95A {dur(w['active_p95_us']):>7}{p95_s}"
        f"  {w['status']}{breaches}"
    )


def report_lines(report: dict[str, Any]) -> list[str]:
    t, shadow = report["totals"], report["shadow"]
    pol = report["policy"]
    lines = [
        f"replay      {report['mode']}, {_source_line(report['replay'])};"
        f" evidence: {report['evidence_label']}",
        f"active      {report['active']['ref']}  artifact {short(report['active']['artifact_sha256'])}",
        "shadow      " + (f"{shadow['ref']}  artifact {short(shadow['artifact_sha256'])}" if shadow else "-"),
        f"subject     {report['subject']} (the release under watch)"
        f"  policy {pol['policy_id']} r{pol['revision']} {short(pol['digest'])}",
    ]
    inj = report["injected"]
    if inj:
        lines.append(
            f"INJECTED    {inj['ref']}: +{inj['latency_ms']} ms per call, every {inj['error_every'] or '-'}th"
            f" call fails (expected error rate {pct(inj['expected_error_rate'])})"
        )
    lines.append(
        f"samples     {t['attempted']} attempted, {t['samples']} {t['sample_definition']},"
        f" {t['replay_span_s']} s of replay time"
    )
    lines.append(side_line("active", t["active"]))
    if shadow:
        lines.append(side_line("shadow", t["shadow"]))
        d, lat = t["disagreement"], t["latency_delta"]
        missing = ", ".join(f"{k} {v}" for k, v in t["missing_pairs"].items()) or "none"
        lines.append(
            f"pairs       {t['valid_pairs']} valid, missing: {missing};"
            f" disagreement {d['count']}/{d['denominator']} ({pct(d['rate'])})"
        )
        lines.append(
            f"latency     shadow - active, paired: p50 {dur(lat['shadow_minus_active_paired_p50_us'])}"
            f" p95 {dur(lat['shadow_minus_active_paired_p95_us'])};"
            f" p95 ratio shadow/active {lat['p95_ratio_shadow_over_active']}"
        )
    quality = report["quality"]
    if quality["reported"]:
        for side in ("active", "shadow"):
            if side in quality:
                q = quality[side]
                c = q["critical"]
                lines.append(
                    f"quality     {side:<7} acc {num(q['accuracy'])} macroF1 {num(q['macro_f1'])}"
                    f" {c['label']} P {num(c['precision'])}/{c['precision_denominator']}"
                    f" R {num(c['recall'])}/{c['recall_denominator']}  ({quality['labeled']} labeled)"
                )
    else:
        lines.append(f"quality     not reported: {quality['reason']}")
    lines += _slice_lines(report["slices"])
    th = pol["thresholds"]
    lines.append(
        f"windows     {th['window_s']} s of replay time each;"
        f" a check counts with >= {th['min_window_samples']}"
        f" samples ({report['windows_evicted']} older windows evicted)"
    )
    lines += [_window_line(w) for w in report["windows"]]
    for c in report["checks"]:
        lines.append(
            f"check       {c['check']:<20} {c['status']:<20} value {c['value']} limit {c['limit']}"
            f" n={c['denominator']}" + (f"  {c['detail']}" if c.get("detail") else "")
        )
    health = report["health"]
    alarm = health["alarm"]
    line = f"HEALTH      {health['status'].upper()}"
    if health["reasons"]:
        line += f"  ({'; '.join(health['reasons'])})"
    if alarm:
        line += (
            f"  windows w{alarm['from_window']:02d}-w{alarm['to_window']:02d},"
            f" raised at {alarm['raised_at_replay_s']} s replay time"
        )
    lines.append(line)
    return lines


def run_lines(run: StagingRun) -> list[str]:
    lines = [f"session     {run.session_id}  frames {run.frames}  error {run.error or '-'}"]
    if run.load is not None:
        lines.append(load_line(run.load).strip())
    p = run.product
    events = ", ".join(f"{k} {v}" for k, v in p["events"].items()) or "none"
    gestures = ", ".join(f"{k} {v}" for k, v in p["overlay_gestures"].items()) or "none"
    flags = sorted({f for a in p["anomalies"] for f in a["flags"]})
    alerts = f"{len(p['anomalies'])}" + (f" ({', '.join(flags)})" if flags else "")
    lines += [
        f"product     events: {events}",
        f"            overlay gestures: {gestures}; alerts: {alerts};"
        f" hands branch failures {run.branch_failures.get('hands', 0)}",
        f"            product stream sha256 {p['digest']}",
        f"            detector geometry sha256 {p['detector_geometry_digest']} (not compared)",
    ]
    return lines


def load_profile(name: str) -> RuleProfile:
    from backend.anomaly.profiles import load_builtin_profiles

    profiles = load_builtin_profiles(get_settings().rules_dir)
    if name not in profiles:
        raise SystemExit(f"no built-in rule profile {name!r} (have: {', '.join(sorted(profiles))})")
    return profiles[name]


def resolve_offline(store: ReleaseStore, ref: str, spec: EvalSpec) -> tuple[Predictor, dict[str, str]]:
    manifest = store.manifest(ref)
    _, model = store.resolve(manifest, spec)
    return model, identity(manifest.ref, manifest.digest, manifest.artifact.sha256)


def keep_report(args: argparse.Namespace, report: dict[str, Any], default_name: str) -> None:
    if args.out is not None:
        write_json(args.out, report)
        print(f"written     {args.out.name}")
    if args.state_dir is None:
        return
    path, sha = save_report(args.state_dir, args.name or default_name, report)
    print(f"saved       monitoring/reports/{path.name}  sha256 {sha}")
    if report["health"]["status"] == "alarm":
        signal = record_signal(args.state_dir, report, path, sha)
        print(f"SIGNAL      {operator_line(signal)}")
        print("next        decide: ack --signal N --decision rollback|keep|investigate; a rollback cites it")


def compact_utc() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def cmd_shadow_replay(args: argparse.Namespace) -> int:
    policy, spec = load_monitor_policy(args.monitor_policy), load_spec(args.spec)
    injection: Injection | None = args.inject
    if args.candidate is not None and args.against_previous:
        print("refused     give --candidate or --against-previous, not both")
        return EXIT_REFUSED
    if args.source == "video":
        if args.state_dir is None or args.video is None:
            print("refused     --source video needs --state-dir and --video")
            return EXIT_REFUSED
        return shadow_replay_video(args, policy, spec, injection)
    try:
        cohort = load_fixture(args.fixture) if args.source == "fixture" else load_heldout(args.cache, spec)
        if args.state_dir is not None:
            state = staging.open_state(args.state_dir)
            store, pointer = state.store, state.pointer()
            active_ref = args.active or pointer.active_ref
            shadow_ref = args.candidate or (pointer.previous_ref if args.against_previous else None)
        else:
            store, active_ref, shadow_ref = ReleaseStore(args.store), args.active, args.candidate
        if active_ref is None:
            raise RefusedError("no active release: give --active, or a --state-dir with one active")
        if args.against_previous and shadow_ref is None:
            raise RefusedError("there is no previous release to compare the active release with")
        active_model, active_id = resolve_offline(store, active_ref, spec)
        shadow_model, shadow_id = (None, None)
        if shadow_ref is not None:
            shadow_model, shadow_id = resolve_offline(store, shadow_ref, spec)
    except (RefusedError, ArtifactError) as exc:
        print(f"refused     {exc}")
        return EXIT_REFUSED
    subject: Side = "shadow" if args.candidate is not None else "active"
    aggregator = replay_cohort(
        cohort,
        maybe_inject(active_model, active_ref, injection),
        maybe_inject(shadow_model, shadow_ref, injection) if shadow_model is not None else None,
        policy,
        spec,
        subject=subject,
        replay_hz=args.replay_hz,
        repeat=args.repeat,
        limit=args.limit,
    )
    cases = min(len(cohort), args.limit) if args.limit is not None else len(cohort)
    report = build_report(
        aggregator,
        mode="offline",
        evidence_label=cohort.mode,
        replay={
            "kind": "cohort",
            "cohort_id": cohort.cohort_id,
            "cohort_digest": cohort.digest,
            "cases": cases,
            "repeat": args.repeat,
            "replay_hz": args.replay_hz,
            "labeled": True,
            "distinct_groups": len(set(cohort.groups[:cases])),
        },
        active=active_id,
        shadow=shadow_id,
        injection=injection,
    )
    print("\n".join(report_lines(report)))
    keep_report(args, report, f"{compact_utc()}-{args.source}-{subject}")
    return EXIT_HEALTH[report["health"]["status"]]


def shadow_replay_video(
    args: argparse.Namespace, policy: MonitorPolicy, spec: EvalSpec, injection: Injection | None
) -> int:
    profile = load_profile(args.profile)

    def run(enabled: bool) -> StagingRun:
        return replay_staging(
            args.state_dir,
            args.video,
            get_settings(),
            policy,
            spec,
            profile=profile,
            fps=args.fps,
            timeout=args.timeout,
            shadow_ref=args.candidate,
            against_previous=args.against_previous,
            shadow_enabled=enabled,
            injection=injection,
        )

    try:
        on = run(True)
        off = run(False) if args.compare_disabled or args.control else None
        control = run(False) if args.control else None
    except ReleaseNotReadyError as exc:
        print(f"not ready   {exc}")
        return EXIT_NOT_READY
    except RefusedError as exc:
        print(f"refused     {exc}")
        return EXIT_REFUSED
    if on.report is None:
        raise RuntimeError("a shadow-on replay always has a report")
    report = on.report
    print("--- shadow on" if report["shadow"] else "--- session (no shadow release)")
    print("\n".join(run_lines(on)))
    same = True
    if off is not None:
        print("--- shadow disabled (same video, same active release, plain VG-03 session path)")
        print("\n".join(run_lines(off)))
        same = off.product["digest"] == on.product["digest"]
        report["side_effect_check"] = {
            "compared": "product stream: every event but status, without volatile ids, wall-clock"
            f" fields and the detector geometry ({DETECTOR_GEOMETRY})",
            "shadow_on": on.product,
            "shadow_off": off.product,
            "identical": same,
        }
        if control is not None:
            print("--- control: shadow disabled again (is the pipeline itself reproducible?)")
            print("\n".join(run_lines(control)))
            report["side_effect_check"]["control_shadow_off_again"] = {
                "product": control.product,
                "product_identical_to_shadow_off": control.product["digest"] == off.product["digest"],
                "detector_geometry_identical_to_shadow_off": control.product["detector_geometry_digest"]
                == off.product["detector_geometry_digest"],
            }
            geometry = report["side_effect_check"]["control_shadow_off_again"]
            print(
                "CONTROL     shadow off twice: product stream"
                f" {'identical' if geometry['product_identical_to_shadow_off'] else 'DIFFERENT'},"
                " detector geometry"
                f" {'identical' if geometry['detector_geometry_identical_to_shadow_off'] else 'different'}"
            )
        verdict = (
            "none: the product stream is identical with the shadow on and off"
            if same
            else "DETECTED: the product stream differs with the shadow on"
        )
        print(f"SIDE EFFECTS {verdict}")
    report["session"] = {
        "frames": on.frames,
        "error": on.error,
        "hands_branch_failures": on.branch_failures.get("hands", 0),
        "product": on.product,
    }
    print("--- report")
    print("\n".join(report_lines(report)))
    keep_report(args, report, f"{compact_utc()}-video-{report['subject']}")
    if not same:
        return EXIT_SIDE_EFFECT
    return EXIT_HEALTH[report["health"]["status"]]


def cmd_ack(args: argparse.Namespace) -> int:
    try:
        record = record_decision(args.state_dir, args.signal, args.decision, args.note)
    except RefusedError as exc:
        print(f"refused     {exc}")
        return EXIT_REFUSED
    print(f"recorded    {operator_line(record)}")
    if args.decision == "rollback":
        print(
            "next        rollback --state-dir ... --expected-generation N --operation-id ID"
            f" --signal {args.signal}"
        )
    return 0


def parse_segment(text: str) -> tuple[str, float]:
    source, sep, seconds = text.rpartition(":")
    if not sep or not source:
        raise argparse.ArgumentTypeError(f"expected IMAGE:SECONDS or blank:SECONDS, got {text!r}")
    try:
        value = float(seconds)
    except ValueError:
        raise argparse.ArgumentTypeError(f"seconds must be a number in {text!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"seconds must be positive in {text!r}")
    return source, value


def cmd_make_clip(args: argparse.Namespace) -> int:
    """A replay clip from still images (each frame slightly shifted, scaled and turned, so the
    landmarks vary) and blank stretches with no hand. Deterministic for the same inputs."""
    import hashlib

    import cv2

    rng = np.random.default_rng(args.seed)
    images: dict[str, Any] = {}
    size: tuple[int, int] | None = None
    for source, _ in args.segments:
        if source == "blank" or source in images:
            continue
        # Check first: once ultralytics is imported its cv2.imread patch raises on a missing file.
        image = cv2.imread(source) if Path(source).is_file() else None
        if image is None:
            raise SystemExit(f"cannot read image {Path(source).name}")
        if size is None:
            size = (int(image.shape[1]), int(image.shape[0]))
        images[source] = cv2.resize(image, size) if (image.shape[1], image.shape[0]) != size else image
    if size is None:
        raise SystemExit("make-clip needs at least one image segment")
    width, height = size
    first = next(iter(images.values()))
    wall = np.full_like(first, np.median(first.reshape(-1, 3), axis=0).astype(np.uint8))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter.fourcc(*"mp4v"), args.fps, size)
    frames = 0
    for source, seconds in args.segments:
        for _ in range(round(seconds * args.fps)):
            if source == "blank":
                writer.write(wall)
            else:
                angle, scale = rng.uniform(-4, 4), rng.uniform(0.97, 1.03)
                matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, scale)
                shift = rng.uniform(-0.015, 0.015, size=2) * np.array([width, height], dtype=np.float64)
                matrix[:, 2] = matrix[:, 2] + shift
                writer.write(cv2.warpAffine(images[source], matrix, size, borderMode=cv2.BORDER_REPLICATE))
            frames += 1
    writer.release()
    for source in images:
        digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
        print(f"image       {Path(source).name}  sha256 {digest}")
    plan = ", ".join(f"{'blank' if s == 'blank' else Path(s).name} {sec:g}s" for s, sec in args.segments)
    print(f"clip        {frames} frames {width}x{height} at {args.fps:g} fps ({plan})")
    print(f"            sha256 {hashlib.sha256(args.out.read_bytes()).hexdigest()}")
    return 0


def _force_remove(func: Callable[..., Any], path: str, _exc: object) -> None:
    os.chmod(path, 0o700)  # the release store writes artifacts read-only
    func(path)


PASS_REF, BASE_REF = f"{FIXTURE_MODEL_ID}@candidate-pass-1", f"{FIXTURE_MODEL_ID}@baseline-1"


class Drill:
    """The scripted staging incident (``drill``): one timeline, three staging sessions."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.dir: Path = args.state_dir
        self.policy = load_monitor_policy(args.monitor_policy)
        self.spec = load_spec()
        self.gate = load_policy()
        self.profile = load_profile(args.profile)
        self.settings = get_settings()
        self.injection = Injection(PASS_REF, args.latency_ms, args.error_every)
        self.start = time.monotonic()
        self.timeline: list[dict[str, Any]] = []

    def mark(self, label: str) -> dict[str, Any]:
        entry = {"utc": utc_now(), "elapsed_s": round(time.monotonic() - self.start, 1), "step": label}
        self.timeline.append(entry)
        print(f"\n=== {entry['utc']}  +{entry['elapsed_s']:6.1f}s  {label}")
        return entry

    def session(self, **kw: Any) -> StagingRun:
        a = self.args
        run = replay_staging(
            self.dir, a.video, self.settings, self.policy, self.spec,
            profile=self.profile, fps=a.fps, timeout=a.timeout, **kw,
        )  # fmt: skip
        print("\n".join(run_lines(run)))
        return run

    def keep(self, name: str, run: StagingRun) -> tuple[dict[str, Any], Path, str]:
        if run.report is None:
            raise RuntimeError("a drill session always runs with the shadow tap")
        report = run.report | {"session": {"frames": run.frames, "product": run.product}}
        print("\n".join(report_lines(report)))
        path, sha = save_report(self.dir, name, report)
        print(f"saved       monitoring/reports/{path.name}  sha256 {sha}")
        return report, path, sha

    def setup(self) -> Path:
        self.mark("setup: fixture releases, gate evidence, bootstrap the baseline")
        ignore_in_git(self.dir)  # before the first file, so the gate evidence names a clean commit
        store = ReleaseStore(self.dir / "releases")
        install_fixture_models(store, self.spec, self.dir / "work")
        report = evaluate_pair(
            store,
            self.spec,
            self.gate,
            load_fixture(),
            store.manifest(BASE_REF),
            store.manifest(PASS_REF),
            environment=environment(),
            origin_commit=git_commit(),
            created_utc=utc_now(),
        )
        decision = decide(report, self.gate, self.spec)
        evidence = self.dir / "evidence" / "pass.json"
        body = {"report": report.model_dump(mode="json"), "decision": decision.model_dump(mode="json")}
        write_json(evidence, body)
        print("\n".join(decision_lines(decision)))
        event, _ = staging.bootstrap(self.dir, staging.FIXTURE_NAMESPACE, BASE_REF, "drill-boot")
        print("\n".join(event_lines(event)))
        return evidence

    def run(self) -> int:
        evidence = self.setup()
        ns = staging.FIXTURE_NAMESPACE
        self.mark("pre-activation shadow: the active baseline drives the session, the candidate is shadowed")
        pre = self.session(shadow_ref=PASS_REF)
        pre_report, _, _ = self.keep("01-pre-activation-shadow", pre)

        started = self.mark(
            "activate the candidate (gate pass, expected generation 1): incident window opens"
        )
        event, _ = staging.activate(self.dir, ns, PASS_REF, evidence, 1, "drill-activate", policy=self.gate)
        print("\n".join(event_lines(event)))
        print(
            f"INJECT      {json.dumps(self.injection.describe())}"
            "  (drill only: the candidate's predict calls)"
        )

        self.mark("incident: a NEW staging session on the activated candidate, watched against the previous")
        incident = self.session(against_previous=True, injection=self.injection)
        inc_report, inc_path, inc_sha = self.keep("02-incident", incident)
        if inc_report["health"]["status"] != "alarm":
            print("NO ALARM    the injected fault was not detected; the drill stops here")
            return 1
        signal = record_signal(self.dir, inc_report, inc_path, inc_sha)
        print(f"SIGNAL      {operator_line(signal)}")

        self.mark("operator decision")
        note = (
            f"{', '.join(signal['reasons'])} breached in"
            f" {self.policy.alarm_after_windows}+ consecutive windows"
            f" after activating {PASS_REF}; runbook: roll back, then verify a new session"
        )
        decided = record_decision(self.dir, signal["record_id"], "rollback", note)
        print(f"DECISION    {operator_line(decided)}")

        self.mark("explicit rollback (expected generation 2), citing the signal")
        event, _ = staging.rollback(self.dir, ns, 2, "drill-rollback", signal=signal_citation(signal))
        print("\n".join(event_lines(event)))

        self.mark(
            "verification: a NEW staging session after rollback (the candidate still carries the fault)"
        )
        post = self.session(injection=self.injection)
        post_report, _, _ = self.keep("03-post-rollback", post)
        recovered = (
            post.load is not None
            and post.load.ref == BASE_REF
            and post.load.observed is not None
            and post_report["health"]["status"] == "healthy"
        )
        ended = self.mark("drill end: recovered" if recovered else "drill end: NOT recovered")
        summary = self.summary(started, ended, (pre, incident, post), (pre_report, inc_report, post_report))
        summary |= {"signal": signal, "decision": decided, "recovered": recovered}
        path, sha = save_report(self.dir, "04-drill-summary", summary)
        print(f"\nsummary     monitoring/reports/{path.name}  sha256 {sha}")
        self.print_summary(summary)
        return 0 if recovered else 1

    def summary(
        self,
        started: dict[str, Any],
        ended: dict[str, Any],
        runs: tuple[StagingRun, StagingRun, StagingRun],
        reports: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
    ) -> dict[str, Any]:
        pre, incident, post = runs
        t = reports[1]["totals"]
        a95, s95 = t["active"]["latency"]["p95_us"], t["shadow"]["latency"]["p95_us"]
        observed_ms = None if a95 is None or s95 is None else round((a95 - s95) / 1000, 2)
        return {
            "schema_id": "vg-drill-summary/1",
            "evidence_label": "staging drill: fixture-backed releases, injected fault, real session path",
            "incident": {
                "start_utc": started["utc"],
                "start_event": "candidate activation (the injected fault applies to it from then on)",
                "end_utc": ended["utc"],
                "end_event": "post-rollback session verified healthy on the previous release",
                "duration_s_monotonic": round(ended["elapsed_s"] - started["elapsed_s"], 1),
                "note": "a scripted drill on one machine, including two full replay sessions; not an SLO",
            },
            "injected_vs_observed": {
                "latency_ms": {
                    "injected": self.injection.latency_ms,
                    "observed_p95_delta_vs_previous": observed_ms,
                },
                "error_rate": {
                    "injected": self.injection.describe()["expected_error_rate"],
                    "observed_active": t["active"]["error_rate"],
                },
            },
            "versions": {
                "pre_activation_session": pre.load.ref if pre.load else None,
                "incident_session": incident.load.ref if incident.load else None,
                "post_rollback_session": post.load.ref if post.load else None,
                "post_rollback_observed": post.load.observed if post.load else None,
            },
            "health": {
                "pre_activation_shadow": reports[0]["health"]["status"],
                "incident": reports[1]["health"]["status"],
                "post_rollback": reports[2]["health"]["status"],
            },
            "timeline": self.timeline,
        }

    @staticmethod
    def print_summary(summary: dict[str, Any]) -> None:
        inc, obs, v = summary["incident"], summary["injected_vs_observed"], summary["versions"]
        print(
            f"duration    {inc['start_utc']} -> {inc['end_utc']}"
            f"  ({inc['duration_s_monotonic']} s monotonic; a drill, not an SLO)"
        )
        lat, err = obs["latency_ms"], obs["error_rate"]
        print(
            f"injected    +{lat['injected']} ms/call ->"
            f" observed p95 delta {lat['observed_p95_delta_vs_previous']} ms;"
            f" error rate {pct(err['injected'])} -> observed {pct(err['observed_active'])}"
        )
        print(
            f"versions    pre-activation {v['pre_activation_session']} -> incident {v['incident_session']}"
            f" -> after rollback {v['post_rollback_session']}"
        )
        seen = v["post_rollback_observed"]
        if seen:
            print(
                f"            the new session observed {seen['class']} {seen['confidence']:.4f}"
                f" ({seen['gesture']})"
            )
        print("health      " + ", ".join(f"{k.replace('_', ' ')} {s}" for k, s in summary["health"].items()))
        print(f"RESULT      {'RECOVERED' if summary['recovered'] else 'NOT RECOVERED'}")


def cmd_drill(args: argparse.Namespace) -> int:
    """Bootstrap the fixture baseline, shadow the passing candidate, activate it, inject a fault
    into it, let the health report alarm, record the signal and the decision, roll back
    explicitly and verify a NEW session on the baseline."""
    s: Path = args.state_dir
    if s.exists() and any(s.iterdir()):
        if not args.fresh:
            print(f"refused     {s.name} is not empty; pass --fresh to replace an earlier drill")
            return EXIT_REFUSED
        if not (s / "state.sqlite3").is_file():
            print("refused     --fresh only replaces a staging directory (no state.sqlite3 in it)")
            return EXIT_REFUSED
        shutil.rmtree(s, onerror=_force_remove)
    try:
        return Drill(args).run()
    except (RefusedError, ReleaseNotReadyError) as exc:
        print(f"drill stopped: {exc}")
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    fx = sub.add_parser("make-fixture", help="rewrite the authored v1 fixture cohort")
    fx.add_argument("--out", type=Path, default=FIXTURE_V1)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--spec", type=Path, default=None)

    def cohort_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--mode", choices=("fixture", "heldout"), required=True)
        p.add_argument("--fixture", type=Path, default=FIXTURE_V1)
        p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
        p.add_argument("--timing", action="store_true", help="time per-hand predict (environment-specific)")
        p.add_argument("--out", type=Path, required=True)

    base = sub.add_parser("baseline", help="score arms on one cohort under the frozen spec")
    base.add_argument("--arm", action="append", type=parse_arm, required=True, dest="arms")
    cohort_args(base)
    common(base)

    reg = sub.add_parser("register", help="copy an artifact into the release store and write its manifest")
    reg.add_argument("--store", type=Path, default=DEFAULT_STORE)
    reg.add_argument("--artifact", type=Path, required=True)
    reg.add_argument("--model-id", required=True)
    reg.add_argument("--version", required=True)
    reg.add_argument("--min-confidence", type=float, default=0.6)
    reg.add_argument("--middle-finger-confidence", type=float, default=0.8)
    reg.add_argument("--test-only", action="store_true")
    reg.add_argument("--provenance", action="append", default=[], type=key_value, help="KEY=VALUE")
    common(reg)

    fm = sub.add_parser("fixture-models", help="register the authored fixture baseline and candidates")
    fm.add_argument("--store", type=Path, default=DEFAULT_STORE)
    common(fm)

    ev = sub.add_parser(
        "evaluate", help="paired evaluation and gate decision; exit 0 pass, 2 fail, 3 rejected"
    )
    ev.add_argument("--store", type=Path, default=DEFAULT_STORE)
    ev.add_argument("--baseline", required=True, help="MODEL_ID@VERSION")
    ev.add_argument("--candidate", required=True, help="MODEL_ID@VERSION")
    ev.add_argument("--policy", type=Path, default=None)
    cohort_args(ev)
    common(ev)

    gt = sub.add_parser("gate", help="recompute a stored decision from its report and the pinned policy")
    gt.add_argument("--result", type=Path, required=True)
    gt.add_argument("--policy", type=Path, default=None)
    common(gt)

    def state_dir(p: argparse.ArgumentParser) -> None:
        p.add_argument("--state-dir", type=Path, required=True, help="the staging environment's directory")

    def mutation(p: argparse.ArgumentParser, *, generation: bool = True) -> None:
        state_dir(p)
        p.add_argument("--namespace", choices=NAMESPACES, required=True)
        p.add_argument("--operation-id", required=True, help="repeat it to retry the same operation safely")
        if generation:
            p.add_argument("--expected-generation", type=int, required=True)

    st = sub.add_parser("status", help="active/previous release, generation, history and session loads")
    state_dir(st)
    st.add_argument("--json", action="store_true")

    bs = sub.add_parser("bootstrap", help="create an empty staging state and activate a verified baseline")
    mutation(bs, generation=False)
    bs.add_argument("--release", required=True, help="MODEL_ID@VERSION registered in <state-dir>/releases")

    ac = sub.add_parser("activate", help="activate a candidate with passing gate evidence for this namespace")
    mutation(ac)
    ac.add_argument("--release", required=True, help="MODEL_ID@VERSION, the evidence's candidate")
    ac.add_argument("--evidence", type=Path, required=True, help="the evaluate --out file")
    ac.add_argument("--policy", type=Path, default=None)

    rb = sub.add_parser("rollback", help="make the previous release active again")
    mutation(rb)
    rb.add_argument("--signal", type=int, default=None, help="the operator signal this rollback answers")

    pr = sub.add_parser("probe-session", help="start one staging session on a video and report its load")
    state_dir(pr)
    pr.add_argument("--video", type=Path, required=True)
    pr.add_argument("--fps", type=float, default=5.0)
    pr.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for the video to finish")

    def inject(text: str) -> Injection:
        try:
            return Injection.parse(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from None

    sr = sub.add_parser(
        "shadow-replay",
        help="replay with a shadow release: aggregate health report, no state change, no product output",
    )
    sr.add_argument("--source", choices=("fixture", "heldout", "video"), required=True)
    sr.add_argument(
        "--state-dir", type=Path, default=None, help="staging environment (active release, reports)"
    )
    sr.add_argument(
        "--store", type=Path, default=DEFAULT_STORE, help="offline release store, without --state-dir"
    )
    sr.add_argument("--active", default=None, help="offline MODEL_ID@VERSION (default: the active release)")
    sr.add_argument("--candidate", default=None, help="the shadow release under watch")
    sr.add_argument(
        "--against-previous", action="store_true", help="watch the active release vs the previous"
    )
    sr.add_argument(
        "--inject", type=inject, default=None, help="drill fault: REF:latency_ms=25,error_every=4"
    )
    sr.add_argument("--fixture", type=Path, default=FIXTURE_V1)
    sr.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    sr.add_argument("--replay-hz", type=float, default=10.0, help="cohort cases per second of replay time")
    sr.add_argument("--repeat", type=int, default=1)
    sr.add_argument("--limit", type=int, default=None, help="only the first N cohort cases")
    sr.add_argument("--video", type=Path, default=None)
    sr.add_argument("--fps", type=float, default=5.0)
    sr.add_argument("--timeout", type=float, default=600.0)
    sr.add_argument("--profile", default="exam_strict", help="built-in rule profile for the video session")
    sr.add_argument(
        "--compare-disabled", action="store_true", help="video: rerun with the shadow off, compare"
    )
    sr.add_argument(
        "--control",
        action="store_true",
        help="video: also a second shadow-off run (pipeline reproducibility)",
    )
    sr.add_argument("--monitor-policy", type=Path, default=None)
    sr.add_argument("--name", default=None, help="report name under <state-dir>/monitoring/reports")
    sr.add_argument("--out", type=Path, default=None)
    common(sr)

    ak = sub.add_parser("ack", help="record the operator's decision about a signal")
    state_dir(ak)
    ak.add_argument("--signal", type=int, required=True)
    ak.add_argument("--decision", choices=DECISIONS, required=True)
    ak.add_argument("--note", required=True)

    mc = sub.add_parser("make-clip", help="build a replay clip from still images and blank stretches")
    mc.add_argument(
        "--segment",
        action="append",
        type=parse_segment,
        required=True,
        dest="segments",
        help="IMAGE:SECONDS or blank:SECONDS, in order",
    )
    mc.add_argument("--fps", type=float, default=5.0)
    mc.add_argument("--seed", type=int, default=4)
    mc.add_argument("--out", type=Path, required=True)

    dr = sub.add_parser("drill", help="scripted staging incident: inject, alarm, decide, roll back, verify")
    dr.add_argument("--state-dir", type=Path, default=ROOT_DIR / "data" / "staging" / "vg04-drill")
    dr.add_argument("--video", type=Path, required=True)
    dr.add_argument("--fresh", action="store_true", help="replace an earlier drill's staging directory")
    dr.add_argument("--latency-ms", type=float, default=25.0)
    dr.add_argument("--error-every", type=int, default=4)
    dr.add_argument("--fps", type=float, default=5.0)
    dr.add_argument("--timeout", type=float, default=600.0)
    dr.add_argument("--profile", default="exam_strict")
    dr.add_argument("--monitor-policy", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.command == "make-fixture":
        print(f"wrote {write_fixture(args.out).name}")
        return 0
    commands = {
        "baseline": cmd_baseline,
        "register": cmd_register,
        "fixture-models": cmd_fixture_models,
        "evaluate": cmd_evaluate,
        "gate": cmd_gate,
        "status": cmd_status,
        "bootstrap": cmd_bootstrap,
        "activate": cmd_activate,
        "rollback": cmd_rollback,
        "probe-session": cmd_probe_session,
        "shadow-replay": cmd_shadow_replay,
        "ack": cmd_ack,
        "make-clip": cmd_make_clip,
        "drill": cmd_drill,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
