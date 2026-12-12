"""The release gate: a pure function of a stored evaluation report, the pinned policy and the
eval spec, so any decision can be recomputed later from those three files.

Precedence: ``rejected`` (identity, schema, unsupported cohort, missing or non-finite
metric) > ``fail`` (measured regression, failed cases, latency) > ``insufficient_evidence``
(support) > ``pass``. Only a pass names what it authorizes.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.model_release.schemas import (
    ArmReport,
    Check,
    CheckStatus,
    EvaluationReport,
    GateDecision,
    Policy,
)
from backend.model_release.spec import EvalSpec
from backend.model_release.store import label_map_digest

POLICIES = Path(__file__).resolve().parent / "policies"
REQUIRED = (
    ("macro_f1",),
    ("critical", "precision"),
    ("critical", "recall"),
    ("critical", "precision_denominator"),
)


def load_policy(path: Path | None = None) -> Policy:
    return Policy.model_validate(json.loads((path or POLICIES / "gate_v1.json").read_text(encoding="utf-8")))


def _get(metrics: dict[str, Any], keys: tuple[str, ...]) -> Any:
    value: Any = metrics
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            raise KeyError(".".join(keys))
        value = value[key]
    return value


def _identity_checks(report: EvaluationReport, policy: Policy, spec: EvalSpec) -> list[Check]:
    problems = []
    if report.spec.get("digest") != spec.digest or policy.spec_digest != spec.digest:
        problems.append("eval spec digest differs between report, policy and spec")
    if report.policy_sha256 != policy.digest:
        problems.append("report was scored under a different policy")
    cohort_id = report.cohort.get("cohort_id")
    if policy.cohorts.get(str(cohort_id)) != report.mode or report.cohort.get("mode") != report.mode:
        problems.append(f"cohort {cohort_id} is not supported in {report.mode} mode by this policy")
    for arm in (report.baseline, report.candidate):
        m, ident = arm.manifest, arm.identity
        if arm.manifest_sha256 != m.digest:
            problems.append(f"{arm.role} manifest digest does not match its content")
        if ident.get("artifact_sha256") != m.artifact.sha256:
            problems.append(f"{arm.role} scored artifact is not the manifest's")
        if ident.get("thresholds") != m.thresholds.model_dump():
            problems.append(f"{arm.role} scored thresholds are not the manifest's")
        if ident.get("classes_sha256") != m.label_schema.classes_sha256:
            problems.append(f"{arm.role} scored classes are not the manifest's")
        if m.label_schema.label_map_sha256 != label_map_digest(spec):
            problems.append(f"{arm.role} label map is not the spec's")
        if arm.metrics.get("cases") != report.cohort.get("cases"):
            problems.append(
                f"{arm.role} scored {arm.metrics.get('cases')} of {report.cohort.get('cases')} cases"
            )
        if m.test_only and report.mode != "fixture":
            problems.append(f"{arm.role} {m.ref} is test-only and may only be scored on the fixture")
    if report.baseline.manifest.feature_schema != report.candidate.manifest.feature_schema:
        problems.append("baseline and candidate use different feature schemas")
    status: CheckStatus = "rejected" if problems else "pass"
    return [Check(check="identity", status=status, detail="; ".join(problems) or "all identities bind")]


def _metric_check(report: EvaluationReport) -> Check:
    problems = []
    for arm in (report.baseline, report.candidate):
        for keys in REQUIRED:
            try:
                value = _get(arm.metrics, keys)
            except KeyError:
                problems.append(f"{arm.role} {'.'.join(keys)} missing")
                continue
            if value is not None and not (isinstance(value, int | float) and math.isfinite(value)):
                problems.append(f"{arm.role} {'.'.join(keys)} is not finite")
    if report.timing is not None:
        for name, value in (
            ("baseline p95", report.timing.baseline.get("p95")),
            ("candidate p95", report.timing.candidate.get("p95")),
            ("p95 ratio", report.timing.p95_ratio),
        ):
            if value is None or not math.isfinite(value):
                problems.append(f"{name} is not finite")
    status: CheckStatus = "rejected" if problems else "pass"
    return Check(
        check="finite_metrics", status=status, detail="; ".join(problems) or "required metrics finite"
    )


def _failed_cases(report: EvaluationReport) -> Check:
    counts = {arm.role: arm.failed_cases for arm in (report.baseline, report.candidate)}
    bad = any(counts.values())
    return Check(
        check="failed_cases",
        status="fail" if bad else "pass",
        detail="an arm produced no valid output for some cases" if bad else "every case scored by both arms",
        values=counts,
    )


def _support(report: EvaluationReport, policy: Policy, spec: EvalSpec) -> Check:
    rule = policy.support[report.mode]
    support = report.cohort.get("label_support", {})
    short = {
        g.value: support.get(g.value, 0)
        for g in spec.labels
        if support.get(g.value, 0) < rule.min_true_per_label
    }
    predicted = {
        arm.role: int(_get(arm.metrics, ("critical", "precision_denominator")))
        for arm in (report.baseline, report.candidate)
    }
    few = {k: v for k, v in predicted.items() if v < rule.min_predicted_critical}
    problems = []
    if short:
        problems.append(f"labels under {rule.min_true_per_label} true cases: {short}")
    if few:
        problems.append(f"under {rule.min_predicted_critical} predicted {spec.critical.value}: {few}")
    return Check(
        check="cohort_support",
        status="insufficient" if problems else "pass",
        detail="; ".join(problems) or "support meets the policy",
        values={
            "min_true_per_label": rule.min_true_per_label,
            "min_predicted_critical": rule.min_predicted_critical,
            "predicted_critical": predicted,
            "distinct_groups": report.cohort.get("distinct_groups"),
        },
    )


def _drop(name: str, keys: tuple[str, ...], limit: float, base: ArmReport, cand: ArmReport) -> Check:
    b, c = _get(base.metrics, keys), _get(cand.metrics, keys)
    if b is None or c is None:
        return Check(
            check=name,
            status="insufficient",
            detail="undefined (zero denominator)",
            values={"baseline": b, "candidate": c},
        )
    drop = float(b) - float(c)
    ok = drop <= limit + 1e-12
    return Check(
        check=name,
        status="pass" if ok else "fail",
        detail=f"drop {drop:+.4f} vs limit {limit}",
        values={"baseline": b, "candidate": c, "drop": drop, "limit": limit},
    )


def _latency(report: EvaluationReport, policy: Policy) -> Check:
    rule = policy.latency
    gated = report.mode in rule.gated_modes
    if report.timing is None:
        return Check(
            check="latency_p95",
            status="insufficient" if gated else "not_gated",
            detail="not measured" + (" (required in this mode)" if gated else ""),
        )
    t = report.timing
    values = {
        "baseline_p95_us": t.baseline["p95"],
        "candidate_p95_us": t.candidate["p95"],
        "ratio": t.p95_ratio,
        "limit": rule.p95_ratio_max,
    }
    if not gated:
        return Check(
            check="latency_p95",
            status="not_gated",
            detail=f"diagnostic only in {report.mode} mode",
            values=values,
        )
    ok = t.p95_ratio <= rule.p95_ratio_max
    return Check(
        check="latency_p95",
        status="pass" if ok else "fail",
        detail=f"p95 ratio {t.p95_ratio:.3f} vs limit {rule.p95_ratio_max}",
        values=values,
    )


def _decision(
    checks: list[Check], report: EvaluationReport | None, policy: Policy, spec: EvalSpec, **refs: str | None
) -> GateDecision:
    statuses = {c.status for c in checks}
    decision = (
        "rejected"
        if "rejected" in statuses
        else "fail"
        if "fail" in statuses
        else "insufficient_evidence"
        if "insufficient" in statuses
        else "pass"
    )
    mode = report.mode if report is not None else None
    return GateDecision(
        decision=decision,
        reasons=[c.check for c in checks if c.status not in ("pass", "not_gated")],
        checks=checks,
        mode=mode,
        authorizes=policy.authorizes.get(mode) if decision == "pass" and mode is not None else None,
        report_sha256=report.digest if report is not None else None,
        policy_sha256=policy.digest,
        spec_digest=spec.digest,
        cohort_digest=str(report.cohort.get("digest")) if report is not None else None,
        baseline_ref=str(refs["baseline_ref"]),
        baseline_manifest_sha256=refs.get("baseline_manifest_sha256"),
        candidate_ref=str(refs["candidate_ref"]),
        candidate_manifest_sha256=refs.get("candidate_manifest_sha256"),
    )


def decide(report: EvaluationReport, policy: Policy, spec: EvalSpec) -> GateDecision:
    refs = {
        "baseline_ref": report.baseline.manifest.ref,
        "baseline_manifest_sha256": report.baseline.manifest_sha256,
        "candidate_ref": report.candidate.manifest.ref,
        "candidate_manifest_sha256": report.candidate.manifest_sha256,
    }
    checks = _identity_checks(report, policy, spec)
    checks.append(_metric_check(report))
    if any(c.status == "rejected" for c in checks):
        return _decision(checks, report, policy, spec, **refs)
    base, cand = report.baseline, report.candidate
    q = policy.quality
    steps: list[Callable[[], Check]] = [
        lambda: _failed_cases(report),
        lambda: _support(report, policy, spec),
        lambda: _drop("macro_f1", ("macro_f1",), q.macro_f1_drop_max, base, cand),
        lambda: _drop(
            "critical_precision", ("critical", "precision"), q.critical_precision_drop_max, base, cand
        ),
        lambda: _drop("critical_recall", ("critical", "recall"), q.critical_recall_drop_max, base, cand),
        lambda: _latency(report, policy),
    ]
    checks += [step() for step in steps]
    return _decision(checks, report, policy, spec, **refs)


def reject_unscorable(
    reason: str, policy: Policy, spec: EvalSpec, baseline_ref: str, candidate_ref: str
) -> GateDecision:
    """The decision when no report can be produced: a missing, corrupt or incompatible artifact."""
    check = Check(check="artifact", status="rejected", detail=reason)
    return _decision([check], None, policy, spec, baseline_ref=baseline_ref, candidate_ref=candidate_ref)
