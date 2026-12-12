from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from backend.core.types import HandGesture
from backend.hands.learned import GestureModel, LearnedGestureThresholds
from backend.model_release.arms import LearnedArm, Predictions, RulesArm
from backend.model_release.baseline import REPORT_SCHEMA, run_baseline, time_predict
from backend.model_release.cohort import load_fixture
from backend.model_release.metrics import label_metrics, score
from backend.model_release.spec import TimingSpec, load_spec
from tests.test_model_release.conftest import ModelWriter

G = HandGesture
SPEC = load_spec()
SMALL_TIMING = TimingSpec(cases=7, warmup_calls=3, repeats=2, seed=1)


def test_label_metrics_by_hand() -> None:
    truth = [G.FIST, G.FIST, G.PEACE, G.OTHER]
    predicted = [G.FIST, G.OTHER, G.FIST, G.OTHER]
    m = label_metrics(truth, predicted, [G.FIST, G.PEACE, G.OTHER, G.POINT])
    assert m["fist"] == {"support": 2, "predicted": 2, "tp": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5}
    # Never predicted: precision undefined, recall 0, so F1 0.
    assert m["peace"] == {"support": 1, "predicted": 0, "tp": 0, "precision": None, "recall": 0.0, "f1": 0.0}
    assert m["other"]["precision"] == 0.5
    assert m["other"]["recall"] == 1.0
    assert m["other"]["f1"] == pytest.approx(2 / 3)
    # Absent from the cohort: no recall, no F1.
    assert m["point"] == {
        "support": 0,
        "predicted": 0,
        "tp": 0,
        "precision": None,
        "recall": None,
        "f1": None,
    }
    with pytest.raises(ValueError, match="exactly one prediction"):
        label_metrics(truth, predicted[:-1], [G.FIST])


def test_score_averages_f1_over_the_labels_present() -> None:
    cohort = load_fixture()
    perfect = Predictions(cohort.labels, np.zeros(len(cohort), bool), np.zeros(len(cohort), bool))
    m = score(cohort, perfect, SPEC)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["macro_f1_labels"] == [g.value for g in SPEC.labels]
    assert m["critical"] == {
        "label": "middle_finger",
        "precision": 1.0,
        "precision_denominator": 12,
        "recall": 1.0,
        "recall_denominator": 12,
    }
    # 12 cases per shape: only open_palm and other (two shapes each, 24 cases) reach 20.
    assert m["too_small_labels"] == ["fist", "point", "peace", "thumb", "middle_finger", "pinch"]
    assert (m["abstention_rate"], m["fallback_rate"]) == (0.0, 0.0)


def test_the_rules_get_every_authored_shape_right() -> None:
    cohort = load_fixture()
    predictions = RulesArm().predict(cohort)
    assert predictions.gestures == cohort.labels
    identity = RulesArm().identity()
    assert identity["kind"] == "rules"
    assert identity["artifact_name"] == "rules:joint-angle"


def test_the_rules_need_world_landmarks() -> None:
    with pytest.raises(ValueError, match="3D world landmarks"):
        RulesArm().predict(replace(load_fixture(), world=None))


def test_the_batched_learned_arm_matches_the_live_predict_call(write_model: ModelWriter) -> None:
    path = write_model()
    arm = LearnedArm(path)
    live = GestureModel.load(path)
    cohort = load_fixture()
    batched = arm.predict(cohort)
    expected = tuple(
        live.predict(cohort.points[i], float(cohort.aspects[i])).gesture for i in range(len(cohort))
    )
    assert batched.gestures == expected
    identity = arm.identity()
    assert identity["artifact_name"] == "model.npz"
    assert identity["artifact_bytes"] == path.stat().st_size
    assert identity["layers"] == [[62, 16], [16, 6]]
    assert identity["thresholds"] == {"min_confidence": 0.6, "middle_finger_confidence": 0.8}


def test_abstention_counts_a_gesture_below_its_threshold(write_model: ModelWriter) -> None:
    cohort = load_fixture()
    # 6 classes, logit gap g: p = e^g / (e^g + 5). g = 2.9 gives 0.78, under the 0.8 a rude
    # gesture needs; g = 4 gives 0.92; g = 2.2 gives 0.64, over 0.6 but under 0.9.
    unsure_rude = LearnedArm(write_model(favour="middle_finger", strength=2.9)).predict(cohort)
    assert set(unsure_rude.gestures) == {G.OTHER}
    assert unsure_rude.abstained.all()
    sure_rude = LearnedArm(write_model("b.npz", favour="middle_finger", strength=4.0)).predict(cohort)
    assert set(sure_rude.gestures) == {G.MIDDLE_FINGER}
    assert not sure_rude.abstained.any()
    # A confident "no_gesture" is OTHER without abstaining.
    rest = LearnedArm(write_model("c.npz", favour="no_gesture", strength=4.0)).predict(cohort)
    assert set(rest.gestures) == {G.OTHER}
    assert not rest.abstained.any()
    # Same bytes, stricter thresholds: a config variant, not a model change.
    lenient = LearnedArm(write_model("d.npz", favour="palm", strength=2.2))
    strict = LearnedArm(lenient.path, "strict", LearnedGestureThresholds(min_confidence=0.9))
    assert set(lenient.predict(cohort).gestures) == {G.OPEN_PALM}
    assert strict.predict(cohort).abstained.all()
    assert strict.identity()["artifact_sha256"] == lenient.identity()["artifact_sha256"]
    assert strict.identity()["thresholds_sha256"] != lenient.identity()["thresholds_sha256"]


def test_an_empty_cohort_scores_without_crashing(write_model: ModelWriter) -> None:
    cohort = load_fixture()
    empty = replace(
        cohort,
        case_ids=(),
        points=cohort.points[:0],
        aspects=cohort.aspects[:0],
        labels=(),
        fine=(),
        groups=(),
        world=None,
    )
    predictions = LearnedArm(write_model()).predict(empty)
    assert predictions.gestures == ()
    m = score(empty, predictions, SPEC)
    assert (m["accuracy"], m["macro_f1"], m["abstention_rate"]) == (None, None, None)
    with pytest.raises(ValueError, match="at least one case"):
        time_predict(GestureModel.load(write_model("t.npz")), empty, SMALL_TIMING)


def test_the_fixture_baseline_is_deterministic(write_model: ModelWriter) -> None:
    cohort = load_fixture()
    arms = [LearnedArm(write_model()), RulesArm()]
    first = run_baseline(SPEC, cohort, arms, origin_commit="abc")
    second = run_baseline(SPEC, load_fixture(), [LearnedArm(write_model("again.npz")), RulesArm()])
    assert (
        first["results"]["arms"][0]["identity"]["artifact_sha256"]
        == (second["results"]["arms"][0]["identity"]["artifact_sha256"])
    )
    for a, b in zip(first["results"]["arms"], second["results"]["arms"], strict=True):
        assert {k: v for k, v in a.items() if k != "identity"} == {
            k: v for k, v in b.items() if k != "identity"
        }
    results = first["results"]
    assert results["report_schema"] == REPORT_SCHEMA
    assert results["evidence_mode"] == "fixture"
    assert results["spec"] == SPEC.ref()
    assert results["cohort"]["digest"] == cohort.digest
    assert results["arms"][1]["metrics"]["macro_f1"] == 1.0
    assert first["run"] == {"created_utc": None, "origin_commit": "abc", "environment": {}, "timing": {}}


def test_timing_reports_its_boundary_and_sample_counts(write_model: ModelWriter) -> None:
    spec = replace(SPEC, timing=SMALL_TIMING)
    report = run_baseline(spec, load_fixture(), [LearnedArm(write_model()), RulesArm()], timing=True)
    timing = report["run"]["timing"]
    assert set(timing) == {"learned"}  # the rules are not timed
    t = timing["learned"]
    assert (t["cases"], t["repeats"], t["warmup_calls"], t["samples"]) == (7, 2, 3, 14)
    assert t["boundary"].startswith("GestureModel.predict")
    assert t["unit"] == "microseconds"
    assert 0 < t["p50"] <= t["p95"] <= t["p99"]


def test_baseline_rejects_bad_arms(write_model: ModelWriter, tmp_path: Path) -> None:
    cohort = load_fixture()
    with pytest.raises(ValueError, match="at least one arm"):
        run_baseline(SPEC, cohort, [])
    with pytest.raises(ValueError, match="unique"):
        run_baseline(SPEC, cohort, [RulesArm(), RulesArm()])

    class Short(RulesArm):
        name = "short"

        def predict(self, cohort_: object) -> Predictions:
            none = np.zeros(1, bool)
            return Predictions((G.OTHER,), none, none)

    with pytest.raises(ValueError, match="1 of 120"):
        run_baseline(SPEC, cohort, [Short()])
