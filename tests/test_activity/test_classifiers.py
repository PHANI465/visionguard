from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from backend.activity.heuristic import HeuristicActivityClassifier
from backend.activity.hybrid import HybridActivityClassifier, build_classifier
from backend.activity.model import ActivityGRU, TemporalModelClassifier
from backend.activity.recordings import grouped_split, recordings, synthetic_recordings, window_targets
from backend.activity.smoothing import DwellSmoother
from backend.config import Settings
from backend.core.features import FEATURE_DIM, FEATURE_SCHEMA_VERSION
from backend.core.protocols import ActivityClassifier
from backend.core.testing import fused_stream, make_fused
from backend.core.types import ActivityLabel as Label
from backend.core.types import FusedFeatures
from scripts.evaluate_activity_model import evaluate
from scripts.train_activity_model import train


@pytest.mark.parametrize(
    ("label", "signals"),
    [
        (Label.ABSENT, {"pose_present": False, "face_present": False, "face_count": 2}),
        (Label.MULTIPLE_PEOPLE, {"face_count": 2, "phone_visible": True, "phone_near_face": True}),
        (Label.PHONE_USE, {"phone_visible": True, "phone_near_hand": True, "gaze_off_screen": True}),
        (Label.FOCUSED_WORK, {"hand_near_ear": True}),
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
    partial = [make_fused(phone_visible=i < 3, phone_near_hand=i < 3) for i in range(10)]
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


def _raw(settings: Settings) -> ActivityClassifier:
    deployed = build_classifier(settings)
    assert isinstance(deployed, DwellSmoother)
    return deployed.inner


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
    assert isinstance(_raw(Settings(activity_model_path=path)), HeuristicActivityClassifier)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["metrics"]["loco"] = dict(
        clips=8,
        predictions=100,
        heuristic_version=HeuristicActivityClassifier.name,
        window=30,
        stride=5,
        threshold=0.6,
        heuristic=0.8,
        hybrid=0.8,
    )
    torch.save(checkpoint, path)
    assert isinstance(_raw(Settings(activity_model_path=path)), HeuristicActivityClassifier)
    checkpoint["metrics"]["loco"]["hybrid"] = 0.81
    torch.save(checkpoint, path)
    hybrid = _raw(Settings(activity_model_path=path))
    assert hybrid.predict([make_fused()]).model == "gru-v1"
    assert hybrid.predict([make_fused(pose_present=False, face_present=False)]).label == Label.ABSENT
    assert (
        HybridActivityClassifier(HeuristicActivityClassifier(), model, 1).predict([make_fused()]).model
        == HeuristicActivityClassifier.name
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


@pytest.mark.parametrize(
    ("signals", "slots", "label"),
    [
        ({"head_pitch_deg": -24}, {"pose_15_y": 0.6, "pose_16_y": 0.6}, Label.WRITING),
        ({"head_pitch_deg": -16}, {"pose_15_x": 0.35, "pose_16_x": -0.35, "pose_0_y": -0.7}, Label.READING),
        ({"head_yaw_deg": 34}, {}, Label.LOOKING_AWAY),
        ({"head_pitch_deg": 27}, {}, Label.LOOKING_AWAY),
        (
            {"gaze_off_screen": False},
            {"pose_0_x": 0.5, "pose_7_x": -0.2, "pose_8_x": 0.2, "pose_7_z": 0.5},
            Label.LOOKING_AWAY,
        ),
        ({"phone_visible": True, "hand_near_face": True}, {}, Label.PHONE_USE),
        ({"phone_near_hand": True, "hand_near_face": True}, {}, Label.PHONE_USE),
        ({"hand_near_face": True}, {}, Label.FOCUSED_WORK),
    ],
)
def test_activity_evidence(signals: dict[str, Any], slots: dict[str, float], label: Label) -> None:
    classifier = HeuristicActivityClassifier()
    assert classifier.predict(list(fused_stream(30, slots=slots, **signals))).label == label


def test_phone_use_needs_a_phone_seen() -> None:
    # A hand at the ear counts once a phone appears anywhere in the evidence window.
    window = [make_fused(i, i / 5, hand_near_ear=True, phone_visible=i == 9) for i in range(10)]
    assert HeuristicActivityClassifier().predict(window).label == Label.PHONE_USE
    assert HeuristicActivityClassifier().predict(window[:9]).label == Label.FOCUSED_WORK


def test_writing_beats_region_only_phone_evidence() -> None:
    def frames(phone_near_hand: bool) -> list[FusedFeatures]:
        return [
            make_fused(
                i,
                i / 5,
                head_pitch_deg=-25,
                phone_visible=True,
                phone_near_hand=phone_near_hand,
                slots={"pose_16_y": 0.5, "pose_16_x": i * 0.024},
            )
            for i in range(10)
        ]

    assert HeuristicActivityClassifier().predict(frames(False)).label == Label.WRITING
    assert HeuristicActivityClassifier().predict(frames(True)).label == Label.PHONE_USE


@pytest.mark.parametrize(("seen", "label"), [(7, Label.PHONE_USE), (4, Label.FOCUSED_WORK)])
def test_sustained_phone_without_hand_link(seen: int, label: Label) -> None:
    # The last 7 frames (1.2 s at 5 FPS) form the evidence window; no hand is ever linked.
    start = 1_700_000_000.0
    window = [
        *fused_stream(30 - seen, start_ts=start),
        *fused_stream(seen, start_ts=start + (30 - seen) / 5, start_seq=30 - seen, phone_visible=True),
    ]
    assert HeuristicActivityClassifier().predict(window).label == label


@pytest.mark.parametrize("phase", range(5))
def test_transition_within_two_seconds_at_every_stride_phase(phase: int) -> None:
    classifier = HeuristicActivityClassifier()
    start = 30 + phase
    end = start + 30
    frames = []
    changes = []
    for i in range(end + 15):
        # An isolated phone observation before onset must not flip the window.
        active = start <= i < end or i == 13
        frames.append(make_fused(i, i / 5, phone_visible=active, phone_near_hand=active))
        if (i + 1) % classifier.stride == 0:
            prediction = classifier.predict(frames[-classifier.window_size :])
            if prediction.changed:
                changes.append((i, prediction.label))
    (on, phone), (off, focus) = changes
    assert (phone, focus) == (Label.PHONE_USE, Label.FOCUSED_WORK)
    assert 0 <= (on - start) / 5 <= 2
    assert 0 <= (off - end) / 5 <= 2


def test_clip_training_holds_out_the_whole_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from backend.activity.clips import validate_duration
    from backend.config import get_settings
    from backend.tracking.cache import perception_fingerprint
    from scripts import train_activity_model
    from scripts.evaluate_activity_model import evaluate_clips

    def record(directory: Path, name: str, label: Label) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        frames = list(fused_stream(35, book_visible=label == Label.READING))
        np.savez(
            directory / f"{name}.npz",
            vectors=np.stack([f.vector for f in frames]),
            labels=[label.value] * len(frames),
            timestamps=[f.timestamp for f in frames],
            schema_version=FEATURE_SCHEMA_VERSION,
            perception_fingerprint=perception_fingerprint(get_settings()),
        )
        with (directory / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for f in frames:
                handle.write(json.dumps({"timestamp": f.timestamp, "signals": f.signals.to_dict()}) + "\n")

    def small_synthetic(directory: Path, seed: int) -> None:
        record(directory, "sim_train", Label.READING)
        record(directory, "sim_val", Label.FOCUSED_WORK)

    cache = tmp_path / "clips"
    record(cache, "one", Label.READING)
    record(cache, "two", Label.FOCUSED_WORK)
    with pytest.raises(ValueError, match="incomplete clip cache"):
        validate_duration(recordings(cache)[0], [(0, 20, Label.READING)])
    labels = tmp_path / "labels.csv"
    labels.write_text(
        "file,start_s,end_s,label\none.mp4,0,7,reading\ntwo.mp4,0,7,focused_work\n", encoding="utf-8"
    )
    monkeypatch.setattr(train_activity_model, "synthetic_recordings", small_synthetic)
    path = tmp_path / "model.pt"
    train_activity_model.train_clips(cache, labels, path, 1, 7)
    final = torch.load(path, weights_only=True)
    assert sorted(final["split"]["train"]) == ["one.npz", "sim_train.npz", "two.npz"]
    assert final["metrics"]["loco"]["predictions"] == 14
    report = evaluate_clips(cache, labels, path, "self_track")
    assert "held-out clip checkpoints" in report
    assert "100.0% (14/14)" in report
    wrong = tmp_path / "model.loco" / "one.pt"
    torch.save(final, wrong)
    with pytest.raises(ValueError, match=r"does not hold out one\.npz"):
        evaluate_clips(cache, labels, path, "self_track")
