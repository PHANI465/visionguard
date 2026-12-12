"""Gesture model release tooling. VG-01: the frozen-spec baseline.

    uv run python scripts/model_release.py make-fixture
    uv run python scripts/model_release.py baseline --mode fixture \\
        --arm learned=models/hand_gestures.npz --arm rules --timing --out report.json
    uv run python scripts/model_release.py baseline --mode heldout \\
        --arm learned=models/hand_gestures.npz --timing --out report.json

``--mode fixture`` scores the authored cohort in ``backend/model_release/fixtures`` (no data,
no camera). ``--mode heldout`` scores HaGRIDv2 test-subject hands from the landmark cache that
``scripts/train_gestures.py`` writes (``data/training/hagrid/landmarks.npz``). The rules arm
needs 3D world landmarks, so it runs on the fixture only. See docs/model-release/.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import ROOT_DIR
from backend.model_release.arms import Arm, LearnedArm, RulesArm
from backend.model_release.baseline import run_baseline
from backend.model_release.cohort import FIXTURE_V1, load_fixture, load_heldout, write_fixture
from backend.model_release.spec import load_spec

DEFAULT_CACHE = ROOT_DIR / "data" / "training" / "hagrid" / "landmarks.npz"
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    fx = sub.add_parser("make-fixture", help="rewrite the authored v1 fixture cohort")
    fx.add_argument("--out", type=Path, default=FIXTURE_V1)
    base = sub.add_parser("baseline", help="score arms on one cohort under the frozen spec")
    base.add_argument("--mode", choices=("fixture", "heldout"), required=True)
    base.add_argument("--arm", action="append", type=parse_arm, required=True, dest="arms")
    base.add_argument("--fixture", type=Path, default=FIXTURE_V1)
    base.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    base.add_argument("--spec", type=Path, default=None)
    base.add_argument("--timing", action="store_true", help="time the learned arms (environment-specific)")
    base.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "make-fixture":
        print(f"wrote {write_fixture(args.out).name}")
        return 0
    spec = load_spec(args.spec)
    cohort = load_fixture(args.fixture) if args.mode == "fixture" else load_heldout(args.cache, spec)
    report = run_baseline(
        spec,
        cohort,
        args.arms,
        timing=args.timing,
        environment=environment(),
        origin_commit=git_commit(),
        created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(report, indent=1) + "\n").encode("utf-8"))
    print("\n".join(summary_lines(report)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
