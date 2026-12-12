"""Score arms on one cohort and, optionally, time the learned arm's per-hand predict call.

The report has a deterministic ``results`` part (identities, cohort, metrics) and a ``run``
part (time, environment, timing) that differs between runs and machines.
"""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter_ns

import numpy as np

from backend.hands.learned import GestureModel
from backend.model_release.arms import Arm, LearnedArm
from backend.model_release.cohort import Cohort
from backend.model_release.metrics import fine_slices, score
from backend.model_release.spec import EvalSpec, TimingSpec, canonical_digest

REPORT_SCHEMA = "vg-gesture-baseline/1"
EVIDENCE = {
    "fixture": "fixture: authored landmarks; proves the control path and determinism, not quality",
    "heldout": "held-out: real HaGRIDv2 test-subject landmarks; gesture-only inference, not end-to-end",
}


def time_predict(model: GestureModel, cohort: Cohort, timing: TimingSpec) -> dict[str, object]:
    """Wall time of ``GestureModel.predict(landmarks, aspect)`` per hand, in microseconds."""
    order = np.random.default_rng(timing.seed).permutation(len(cohort))[: timing.cases]
    if not len(order):
        raise ValueError("timing needs at least one case")
    for k in range(timing.warmup_calls):
        i = order[k % len(order)]
        model.predict(cohort.points[i], float(cohort.aspects[i]))
    samples = []
    for _ in range(timing.repeats):
        for i in order:
            start = perf_counter_ns()
            model.predict(cohort.points[i], float(cohort.aspects[i]))
            samples.append(perf_counter_ns() - start)
    us = np.asarray(samples, dtype=np.float64) / 1000
    p50, p95, p99 = (float(v) for v in np.percentile(us, [50, 95, 99]))
    return {
        "boundary": "GestureModel.predict(landmarks, aspect), one hand per call",
        "clock": "time.perf_counter_ns",
        "unit": "microseconds",
        "cases": len(order),
        "warmup_calls": timing.warmup_calls,
        "repeats": timing.repeats,
        "samples": len(samples),
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "mean": float(us.mean()),
    }


def run_baseline(
    spec: EvalSpec,
    cohort: Cohort,
    arms: Sequence[Arm],
    *,
    timing: bool = False,
    environment: dict[str, object] | None = None,
    origin_commit: str | None = None,
    created_utc: str | None = None,
) -> dict[str, object]:
    if not arms:
        raise ValueError("a baseline needs at least one arm")
    if len({a.name for a in arms}) != len(arms):
        raise ValueError("arm names must be unique")
    results_arms = []
    timings: dict[str, object] = {}
    for arm in arms:
        predictions = arm.predict(cohort)
        if len(predictions.gestures) != len(cohort):
            raise ValueError(f"arm {arm.name} returned {len(predictions.gestures)} of {len(cohort)} cases")
        results_arms.append(
            {
                "name": arm.name,
                "identity": arm.identity(),
                "metrics": score(cohort, predictions, spec),
                "fine_slices": fine_slices(cohort, predictions, spec),
                "predictions_sha256": canonical_digest([g.value for g in predictions.gestures]),
            }
        )
        if timing and isinstance(arm, LearnedArm):
            timings[arm.name] = time_predict(arm.model, cohort, spec.timing)
    results = {
        "report_schema": REPORT_SCHEMA,
        "evidence_mode": cohort.mode,
        "evidence_label": EVIDENCE[cohort.mode],
        "spec": spec.ref(),
        "cohort": cohort.summary(spec),
        "arms": results_arms,
    }
    return {
        "results": results,
        "results_sha256": canonical_digest(results),
        "run": {
            "created_utc": created_utc,
            "origin_commit": origin_commit,
            "environment": environment or {},
            "timing": timings,
        },
    }
