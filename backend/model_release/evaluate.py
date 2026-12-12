"""Paired evaluation: baseline and candidate manifests on the identical ordered cohort.

Both arms resolve from the release store, score every case (a case an arm fails on keeps its
place and is counted), and, when asked, are timed interleaved in one process so machine
state affects both alike.
"""

from __future__ import annotations

from time import perf_counter_ns

import numpy as np

from backend.hands.learned import GestureModel
from backend.model_release.arms import LearnedArm
from backend.model_release.baseline import EVIDENCE
from backend.model_release.cohort import Cohort
from backend.model_release.metrics import fine_slices, score
from backend.model_release.schemas import ArmReport, ArmRole, EvaluationReport, Manifest, Policy, TimingReport
from backend.model_release.spec import EvalSpec, TimingSpec, canonical_digest
from backend.model_release.store import ReleaseStore, thresholds_of

FAILED_IDS_KEPT = 20


def _arm(role: ArmRole, manifest: Manifest, store: ReleaseStore, spec: EvalSpec, cohort: Cohort) -> ArmReport:
    path, _ = store.resolve(manifest, spec)
    arm = LearnedArm(path, role, thresholds_of(manifest))
    predictions = arm.predict(cohort)
    failed = predictions.failed if predictions.failed is not None else np.zeros(len(cohort), dtype=bool)
    return ArmReport(
        role=role,
        manifest=manifest,
        manifest_sha256=manifest.digest,
        identity=arm.identity(),
        metrics=score(cohort, predictions, spec),
        fine_slices=fine_slices(cohort, predictions, spec),
        predictions_sha256=canonical_digest([g.value for g in predictions.gestures]),
        failed_cases=predictions.failures,
        failed_case_ids=[cohort.case_ids[i] for i in np.flatnonzero(failed)[:FAILED_IDS_KEPT]],
    )


def _stats(ns: list[int]) -> dict[str, float]:
    us = np.asarray(ns, dtype=np.float64) / 1000
    p50, p95, p99 = (float(v) for v in np.percentile(us, [50, 95, 99]))
    return {"p50": p50, "p95": p95, "p99": p99, "mean": float(us.mean())}


def time_pair(
    baseline: GestureModel, candidate: GestureModel, cohort: Cohort, timing: TimingSpec
) -> TimingReport:
    """Per-hand ``predict`` wall time, alternating which arm goes first on every call."""
    order = np.random.default_rng(timing.seed).permutation(len(cohort))[: timing.cases]
    if not len(order):
        raise ValueError("timing needs at least one case")
    models = (baseline, candidate)
    for k in range(timing.warmup_calls):
        i = order[k % len(order)]
        for model in models:
            model.predict(cohort.points[i], float(cohort.aspects[i]))
    samples: tuple[list[int], list[int]] = ([], [])
    for r in range(timing.repeats):
        for n, i in enumerate(order):
            first = (r + n) % 2
            for arm in (first, 1 - first):
                start = perf_counter_ns()
                models[arm].predict(cohort.points[i], float(cohort.aspects[i]))
                samples[arm].append(perf_counter_ns() - start)
    base, cand = _stats(samples[0]), _stats(samples[1])
    return TimingReport(
        boundary="GestureModel.predict(landmarks, aspect), one hand per call",
        order="interleaved; the arm that runs first alternates per call",
        cases=len(order),
        warmup_calls=timing.warmup_calls,
        repeats=timing.repeats,
        samples_per_arm=len(samples[0]),
        baseline=base,
        candidate=cand,
        p95_ratio=cand["p95"] / base["p95"],
    )


def evaluate_pair(
    store: ReleaseStore,
    spec: EvalSpec,
    policy: Policy,
    cohort: Cohort,
    baseline: Manifest,
    candidate: Manifest,
    *,
    timing: bool = False,
    environment: dict[str, object] | None = None,
    origin_commit: str | None = None,
    created_utc: str | None = None,
) -> EvaluationReport:
    """Raises ArtifactError when either artifact is missing, corrupt or incompatible."""
    base_report = _arm("baseline", baseline, store, spec, cohort)
    cand_report = _arm("candidate", candidate, store, spec, cohort)
    timing_report = None
    if timing:
        timing_report = time_pair(
            store.resolve(baseline, spec)[1], store.resolve(candidate, spec)[1], cohort, spec.timing
        )
    return EvaluationReport(
        spec=spec.ref(),
        policy_sha256=policy.digest,
        mode=cohort.mode,
        evidence_label=EVIDENCE[cohort.mode],
        cohort=cohort.summary(spec),
        baseline=base_report,
        candidate=cand_report,
        timing=timing_report,
        environment=environment or {},
        origin_commit=origin_commit,
        created_utc=created_utc,
    )
