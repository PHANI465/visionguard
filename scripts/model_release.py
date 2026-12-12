"""Gesture model release tooling: the frozen-spec baseline (VG-01), the release store,
paired evaluation and gate (VG-02), staging activation and rollback (VG-03).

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

``--mode fixture`` scores the authored cohort in ``backend/model_release/fixtures`` (no data,
no camera). ``--mode heldout`` scores HaGRIDv2 test-subject hands from the landmark cache that
``scripts/train_gestures.py`` writes (``data/training/hagrid/landmarks.npz``). The rules arm
needs 3D world landmarks, so it runs on the fixture only. Staging mutations exit 0 when
applied (or already applied by the same operation), 4 when refused (nothing changed);
``probe-session`` exits 5 when the release cannot be bound. See docs/model-release/.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from backend.config import ROOT_DIR, get_settings
from backend.core.events import VGEvent
from backend.model_release import staging
from backend.model_release.arms import Arm, LearnedArm, RulesArm
from backend.model_release.baseline import run_baseline
from backend.model_release.cohort import FIXTURE_V1, load_fixture, load_heldout, write_fixture
from backend.model_release.evaluate import evaluate_pair
from backend.model_release.fixture_models import install_fixture_models
from backend.model_release.gate import decide, load_policy, reject_unscorable
from backend.model_release.schemas import EvaluationReport, GateDecision, Thresholds
from backend.model_release.spec import load_spec
from backend.model_release.state import (
    NAMESPACES,
    Event,
    Load,
    RefusedError,
    ReleaseNotReadyError,
    ReleaseState,
    StateError,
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
    return lines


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
    return report_transition(
        args,
        lambda: staging.rollback(args.state_dir, args.namespace, args.expected_generation, args.operation_id),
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

    pr = sub.add_parser("probe-session", help="start one staging session on a video and report its load")
    state_dir(pr)
    pr.add_argument("--video", type=Path, required=True)
    pr.add_argument("--fps", type=float, default=5.0)
    pr.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for the video to finish")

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
    }
    return commands[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
