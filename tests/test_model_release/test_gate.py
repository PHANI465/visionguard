import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from backend.model_release.cohort import Cohort, load_fixture
from backend.model_release.evaluate import evaluate_pair, time_pair
from backend.model_release.fixture_models import install_fixture_models
from backend.model_release.gate import decide, load_policy, reject_unscorable
from backend.model_release.schemas import EvaluationReport, Manifest, TimingReport
from backend.model_release.spec import TimingSpec, load_spec
from backend.model_release.store import ArtifactError, ReleaseStore

SPEC = load_spec()
POLICY = load_policy()


@pytest.fixture
def fixture_store(tmp_path: Path) -> tuple[ReleaseStore, dict[str, Manifest]]:
    store = ReleaseStore(tmp_path / "store")
    return store, install_fixture_models(store, SPEC, tmp_path / "work")


def evaluate(fixture_store: tuple[ReleaseStore, dict[str, Manifest]], candidate: str) -> EvaluationReport:
    store, manifests = fixture_store
    return evaluate_pair(store, SPEC, POLICY, load_fixture(), manifests["baseline-1"], manifests[candidate])


def with_metrics(report: EvaluationReport, role: str, **metrics: Any) -> EvaluationReport:
    arm = getattr(report, role)
    return report.model_copy(update={role: arm.model_copy(update={"metrics": {**arm.metrics, **metrics}})})


def test_the_policy_is_pinned_to_the_spec() -> None:
    assert POLICY.spec_digest == SPEC.digest
    assert POLICY.cohorts == {"gesture-fixture-v1": "fixture", "hagrid2-test-v1": "heldout"}
    assert POLICY.latency.gated_modes == ["heldout"]
    assert POLICY.support["heldout"].min_true_per_label == SPEC.raw["policy_proposal"]["min_true_per_label"]


def test_a_passing_fixture_pair(fixture_store: tuple[ReleaseStore, dict[str, Manifest]]) -> None:
    report = evaluate(fixture_store, "candidate-pass-1")
    decision = decide(report, POLICY, SPEC)
    assert decision.decision == "pass"
    assert decision.authorizes == "fixture-staging"
    assert decision.reasons == []
    assert decision.report_sha256 == report.digest
    assert decision.policy_sha256 == POLICY.digest
    assert decision.cohort_digest == load_fixture().digest
    assert decision.baseline_manifest_sha256 == fixture_store[1]["baseline-1"].digest
    assert decision.candidate_ref == "gesture-fixture@candidate-pass-1"
    assert {c.check: c.status for c in decision.checks}["latency_p95"] == "not_gated"


def test_the_degraded_candidate_fails_on_quality(
    fixture_store: tuple[ReleaseStore, dict[str, Manifest]],
) -> None:
    report = evaluate(fixture_store, "candidate-degraded-1")
    decision = decide(report, POLICY, SPEC)
    assert decision.decision == "fail"
    assert decision.reasons == ["macro_f1", "critical_precision", "critical_recall"]
    assert decision.authorizes is None
    recall = next(c for c in decision.checks if c.check == "critical_recall")
    assert recall.values == {"baseline": 1.0, "candidate": 0.0, "drop": 1.0, "limit": 0.02}


def test_decisions_are_deterministic(fixture_store: tuple[ReleaseStore, dict[str, Manifest]]) -> None:
    a, b = evaluate(fixture_store, "candidate-degraded-1"), evaluate(fixture_store, "candidate-degraded-1")
    assert a.digest == b.digest
    assert decide(a, POLICY, SPEC) == decide(b, POLICY, SPEC)
    reloaded = EvaluationReport.model_validate_json(a.model_dump_json())
    assert reloaded.digest == a.digest
    assert decide(reloaded, POLICY, SPEC) == decide(a, POLICY, SPEC)


@pytest.mark.parametrize("bad", [math.nan, math.inf, "0.9"])
def test_non_finite_metrics_are_rejected(
    fixture_store: tuple[ReleaseStore, dict[str, Manifest]], bad: object
) -> None:
    report = with_metrics(evaluate(fixture_store, "candidate-pass-1"), "candidate", macro_f1=bad)
    decision = decide(report, POLICY, SPEC)
    assert decision.decision == "rejected"
    assert decision.reasons == ["finite_metrics"]


def test_missing_metrics_are_rejected(fixture_store: tuple[ReleaseStore, dict[str, Manifest]]) -> None:
    report = evaluate(fixture_store, "candidate-pass-1")
    arm = report.candidate
    metrics = {k: v for k, v in arm.metrics.items() if k != "critical"}
    report = report.model_copy(update={"candidate": arm.model_copy(update={"metrics": metrics})})
    decision = decide(report, POLICY, SPEC)
    assert decision.decision == "rejected"
    assert "candidate critical.precision missing" in decision.checks[1].detail


def test_an_unsupported_cohort_is_rejected(fixture_store: tuple[ReleaseStore, dict[str, Manifest]]) -> None:
    report = evaluate(fixture_store, "candidate-pass-1")
    renamed = report.model_copy(update={"cohort": {**report.cohort, "cohort_id": "someone-elses-set"}})
    decision = decide(renamed, POLICY, SPEC)
    assert decision.decision == "rejected"
    assert "not supported" in decision.checks[0].detail
    # A test-only candidate outside the fixture is refused too, whatever the cohort.
    heldout = report.model_copy(update={"mode": "heldout"})
    assert "test-only" in decide(heldout, POLICY, SPEC).checks[0].detail


def test_identity_mismatches_are_rejected(fixture_store: tuple[ReleaseStore, dict[str, Manifest]]) -> None:
    report = evaluate(fixture_store, "candidate-pass-1")
    cand = report.candidate
    variants = {
        "manifest digest": cand.model_copy(update={"manifest_sha256": "0" * 64}),
        "scored artifact": cand.model_copy(
            update={"identity": {**cand.identity, "artifact_sha256": "1" * 64}}
        ),
        "scored thresholds": cand.model_copy(
            update={"identity": {**cand.identity, "thresholds": {"min_confidence": 0.5}}}
        ),
        "scored classes": cand.model_copy(update={"identity": {**cand.identity, "classes_sha256": "2" * 64}}),
        "of 120 cases": cand.model_copy(update={"metrics": {**cand.metrics, "cases": 119}}),
    }
    for message, arm in variants.items():
        decision = decide(report.model_copy(update={"candidate": arm}), POLICY, SPEC)
        assert decision.decision == "rejected", message
        assert message in decision.checks[0].detail
    other_policy = POLICY.model_copy(update={"revision": 2})
    assert "different policy" in decide(report, other_policy, SPEC).checks[0].detail
    other_spec = report.model_copy(update={"spec": {**report.spec, "digest": "3" * 64}})
    assert "spec digest" in decide(other_spec, POLICY, SPEC).checks[0].detail


def test_wrong_schemas_do_not_parse(fixture_store: tuple[ReleaseStore, dict[str, Manifest]]) -> None:
    data = evaluate(fixture_store, "candidate-pass-1").model_dump(mode="json")
    with pytest.raises(ValidationError):
        EvaluationReport.model_validate({**data, "schema_id": "vg-gesture-eval-report/2"})
    with pytest.raises(ValidationError):
        EvaluationReport.model_validate({**data, "surprise": 1})
    manifest = fixture_store[1]["baseline-1"].model_dump(mode="json")
    with pytest.raises(ValidationError):
        Manifest.model_validate({**manifest, "feature_schema": "vg-hand-features-63/1"})


def test_failed_cases_fail_the_gate(fixture_store: tuple[ReleaseStore, dict[str, Manifest]]) -> None:
    report = evaluate(fixture_store, "candidate-pass-1")
    arm = report.candidate.model_copy(update={"failed_cases": 3, "failed_case_ids": ["a", "b", "c"]})
    decision = decide(report.model_copy(update={"candidate": arm}), POLICY, SPEC)
    assert decision.decision == "fail"
    assert decision.reasons == ["failed_cases"]


def test_thin_support_is_insufficient_evidence(
    fixture_store: tuple[ReleaseStore, dict[str, Manifest]],
) -> None:
    report = evaluate(fixture_store, "candidate-pass-1")
    strict = POLICY.model_copy(update={"support": {**POLICY.support, "fixture": POLICY.support["heldout"]}})
    rescored = report.model_copy(update={"policy_sha256": strict.digest})
    decision = decide(rescored, strict, SPEC)
    assert decision.decision == "insufficient_evidence"
    assert decision.reasons == ["cohort_support"]
    assert decision.authorizes is None
    # No predicted critical label: precision undefined, so the comparison is insufficient too.
    none = with_metrics(
        report, "candidate", critical={**report.candidate.metrics["critical"], "precision": None}
    )
    assert {c.check: c.status for c in decide(none, POLICY, SPEC).checks}[
        "critical_precision"
    ] == "insufficient"


def timed(report: EvaluationReport, ratio: float) -> EvaluationReport:
    timing = TimingReport(
        boundary="b",
        order="o",
        cases=1,
        warmup_calls=0,
        repeats=1,
        samples_per_arm=1,
        baseline={"p95": 100.0},
        candidate={"p95": 100.0 * ratio},
        p95_ratio=ratio,
    )
    return report.model_copy(update={"timing": timing})


def test_latency_gates_only_where_the_policy_says(
    fixture_store: tuple[ReleaseStore, dict[str, Manifest]],
) -> None:
    report = evaluate(fixture_store, "candidate-pass-1")
    assert {c.check: c.status for c in decide(timed(report, 3.0), POLICY, SPEC).checks}[
        "latency_p95"
    ] == "not_gated"
    gated = POLICY.model_copy(
        update={"latency": POLICY.latency.model_copy(update={"gated_modes": ["fixture"]})}
    )
    report = report.model_copy(update={"policy_sha256": gated.digest})
    assert decide(timed(report, 1.05), gated, SPEC).decision == "pass"
    slow = decide(timed(report, 1.2), gated, SPEC)
    assert (slow.decision, slow.reasons) == ("fail", ["latency_p95"])
    assert decide(report, gated, SPEC).decision == "insufficient_evidence"  # not measured
    assert decide(timed(report, math.nan), gated, SPEC).decision == "rejected"


def test_interleaved_timing(fixture_store: tuple[ReleaseStore, dict[str, Manifest]]) -> None:
    store, manifests = fixture_store
    base = store.resolve(manifests["baseline-1"], SPEC)[1]
    cand = store.resolve(manifests["candidate-pass-1"], SPEC)[1]
    t = time_pair(base, cand, load_fixture(), TimingSpec(cases=6, warmup_calls=2, repeats=3, seed=4))
    assert (t.cases, t.samples_per_arm) == (6, 18)
    assert 0 < t.baseline["p50"] <= t.baseline["p95"]
    assert t.p95_ratio == pytest.approx(t.candidate["p95"] / t.baseline["p95"])
    empty = load_fixture()
    nothing = Cohort(empty.cohort_id, "fixture", (), empty.points[:0], empty.aspects[:0], (), (), ())
    with pytest.raises(ValueError, match="at least one case"):
        time_pair(base, cand, nothing, TimingSpec(1, 0, 1, 0))


def test_a_corrupt_artifact_is_a_separate_rejection(
    fixture_store: tuple[ReleaseStore, dict[str, Manifest]],
) -> None:
    store, manifests = fixture_store
    path = store.artifact_path(manifests["candidate-pass-1"].artifact.sha256)
    path.chmod(0o644)
    path.write_bytes(b"\0" * path.stat().st_size)
    with pytest.raises(ArtifactError, match="do not match their digest"):
        evaluate(fixture_store, "candidate-pass-1")
    decision = reject_unscorable("artifact bytes do not match", POLICY, SPEC, "a@1", "b@1")
    assert decision.decision == "rejected"
    assert decision.reasons == ["artifact"]
    assert decision.report_sha256 is None
    assert decision.mode is None


def test_a_case_with_non_finite_output_is_counted_not_dropped(
    fixture_store: tuple[ReleaseStore, dict[str, Manifest]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.hands.learned import GestureModel

    original = GestureModel.probabilities

    def poisoned(self: GestureModel, points: np.ndarray) -> np.ndarray:
        probs = original(self, points)
        if self.temperature != 1.0:  # only the candidate-pass model (temperature 0.8)
            probs[0] = np.nan
        return probs

    monkeypatch.setattr(GestureModel, "probabilities", poisoned)
    store, manifests = fixture_store
    # The store validates with one hand, which the poison also hits: bypass it for scoring only.
    monkeypatch.setattr(
        ReleaseStore, "resolve", lambda self, m, spec: (self.artifact_path(m.artifact.sha256), None)
    )
    report = evaluate_pair(
        store, SPEC, POLICY, load_fixture(), manifests["baseline-1"], manifests["candidate-pass-1"]
    )
    assert report.candidate.failed_cases == 1
    assert report.candidate.failed_case_ids == [load_fixture().case_ids[0]]
    assert report.candidate.metrics["cases"] == 120
    # One open palm scored as "other": macro F1 drops ~0.003 (within 0.01), yet the gate fails.
    decision = decide(report, POLICY, SPEC)
    assert (decision.decision, decision.reasons) == ("fail", ["failed_cases"])
