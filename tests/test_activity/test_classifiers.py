from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from backend.activity.heuristic import HeuristicActivityClassifier
from backend.activity.hybrid import HybridActivityClassifier, build_classifier
from backend.activity.model import ActivityGRU, TemporalModelClassifier
from backend.activity.recordings import grouped_split, recordings, synthetic_recordings, window_targets
from backend.config import Settings
from backend.core.features import FEATURE_DIM, FEATURE_SCHEMA_VERSION
from backend.core.testing import fused_stream, make_fused
from backend.core.types import ActivityLabel as Label
from scripts.evaluate_activity_model import evaluate
from scripts.train_activity_model import train


@pytest.mark.parametrize(
    ("label", "signals"),
    [
        (Label.ABSENT, {"pose_present": False, "face_present": False, "face_count": 2}),
        (Label.MULTIPLE_PEOPLE, {"face_count": 2, "phone_visible": True, "phone_near_face": True}),
        (Label.PHONE_USE, {"phone_visible": True, "phone_near_hand": True, "gaze_off_screen": True}),
        (Label.PHONE_USE, {"hand_near_ear": True}),
        (Label.LOOKING_AWAY, {"gaze_off_screen": True}),
        (Label.REACHING, {"reaching": True}),
        (Label.READING, {"book_visible": True}),
        (Label.READING, {"head_pitch_deg": -17}),
        (Label.IDLE, {"eyes_closed": True}),
        (Label.IDLE, {"posture": "slouching", "gaze_stability": 0.1}),
        (Label.FOCUSED_WORK, {}),
    ],
)
def test_window_labels(label: Label, signals: dict[str, Any]) -> None:
    prediction = HeuristicActivityClassifier().predict(list(fused_stream(10, **signals)))
    assert prediction.label == label
    assert prediction.confidence == 1
    assert set(prediction.probabilities) == set(Label)
    assert sum(prediction.probabilities.values()) == pytest.approx(1)


def test_temporal_labels_and_short_window() -> None:
    classifier = HeuristicActivityClassifier()
    assert classifier.predict([make_fused()]).label == Label.FOCUSED_WORK
    talking = classifier.predict([make_fused(i, i / 5, mar=0.4 * (i % 2)) for i in range(10)])
    assert talking.label == Label.TALKING
    assert talking.changed
    writing = [
        make_fused(i, i / 5, head_pitch_deg=-25, slots={"pose_16_y": 0.5, "pose_16_x": i * 0.024})
        for i in range(10)
    ]
    assert classifier.predict(writing).label == Label.WRITING
    assert classifier.predict(writing[:1]).label == Label.READING


def test_hybrid_hysteresis_and_overrides(tmp_path: Path) -> None:
    hybrid = HybridActivityClassifier(HeuristicActivityClassifier(), None, 0.9)
    assert not hybrid.predict([make_fused()]).changed
    partial = [make_fused(phone_visible=i < 3, phone_near_hand=True) for i in range(10)]
    held = hybrid.predict(partial)
    assert held.label == Label.FOCUSED_WORK
    assert not held.changed
    partial = [make_fused(person_count=2 if i < 4 else 1) for i in range(10)]
    override = hybrid.predict(partial)
    assert override.label == Label.MULTIPLE_PEOPLE
    assert override.changed
    assert (
        build_classifier(Settings(activity_model_path=tmp_path / "missing")).predict([make_fused()]).label
        == Label.FOCUSED_WORK
    )


def test_gru_schema_shape_and_hybrid(tmp_path: Path) -> None:
    net = ActivityGRU()
    assert net(torch.zeros(2, 7, FEATURE_DIM)).shape == (2, len(Label))
    path = tmp_path / "model.pt"
    torch.save({"schema_version": 999}, path)
    with pytest.raises(ValueError, match="schema_version mismatch"):
        TemporalModelClassifier(path)
    with torch.no_grad():
        net.head.weight.zero_()
        net.head.bias.zero_()
        net.head.bias[list(Label).index(Label.REACHING)] = 9
    torch.save(
        dict(
            state_dict=net.state_dict(),
            schema_version=FEATURE_SCHEMA_VERSION,
            labels=[s.value for s in Label],
            window=30,
            stride=5,
            mean=[0.0] * FEATURE_DIM,
            std=[1.0] * FEATURE_DIM,
            metrics={},
            created_at="test",
        ),
        path,
    )
    model = TemporalModelClassifier(path)
    assert model.predict([make_fused()]).label == Label.REACHING
    hybrid = build_classifier(Settings(activity_model_path=path))
    assert hybrid.predict([make_fused()]).model == "gru-v1"
    assert hybrid.predict([make_fused(pose_present=False, face_present=False)]).label == Label.ABSENT
    assert (
        HybridActivityClassifier(HeuristicActivityClassifier(), model, 1).predict([make_fused()]).model
        == "heuristic-v1"
    )


def test_training_and_held_out_evaluation(tmp_path: Path) -> None:
    synthetic_recordings(tmp_path)
    records = recordings(tmp_path)
    assert [len(g) for g in grouped_split(records, 7)] == [8, 1, 1]
    path = tmp_path / "smoke.pt"
    assert 0 <= train(tmp_path, path, 2) <= 1
    checkpoint = torch.load(path, weights_only=True)
    split = checkpoint["split"]
    assert len({name for names in split.values() for name in names}) == 10
    assert sum(len(group) for group in split.values()) == 10
    held = [r for r in records if r.path.name in split["train"]]
    assert np.allclose(np.concatenate([r.vectors for r in held]).mean(axis=0), checkpoint["mean"], atol=1e-5)
    out = tmp_path / "report.md"
    evaluate(tmp_path, path, out)
    report = out.read_text(encoding="utf-8")
    assert all(f"## {name}" in report for name in ("Heuristic", "GRU", "Hybrid"))
    assert report.count("Confusion matrix") == 3
    assert report.count("Frame-level anomaly ROC AUC:") == 3
    assert "unavailable" not in report


def test_window_majority_and_gaps() -> None:
    labels = np.array([0] * 20 + [1] * 6 + [2] * 4 + [-1], dtype=np.int64)
    assert window_targets(labels, 30, 1) == [(0, 1)]
