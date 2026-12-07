from pathlib import Path

import numpy as np
import pytest

from backend.core.types import HandGesture
from backend.hands.learned import (
    MERGED,
    GestureModel,
    LearnedGestureThresholds,
    gesture_for,
    hand_features,
    mirror,
)

RNG = np.random.default_rng(3)
HAND = RNG.uniform(0.3, 0.7, (1, 21, 2))


def rotate(points: np.ndarray, degrees: float) -> np.ndarray:
    rad = np.radians(degrees)
    rot = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
    return np.asarray(points @ rot.T)


def test_features_ignore_position_size_and_rotation() -> None:
    base = hand_features(HAND)
    assert base.shape == (1, 62)
    assert base.dtype == np.float32
    moved = hand_features(rotate(HAND, 73) * 2.5 + 0.4)
    np.testing.assert_allclose(moved, base, atol=1e-4)
    assert not np.allclose(hand_features(mirror(HAND)), base, atol=1e-3)  # a mirror is a new shape


def test_the_class_map() -> None:
    assert MERGED["peace_inverted"] == "peace"
    assert gesture_for("middle_finger") == HandGesture.MIDDLE_FINGER
    assert gesture_for("stop") == HandGesture.OPEN_PALM
    assert gesture_for("call") == HandGesture.OTHER  # the phone sign is not a phone
    assert gesture_for("no_gesture") == HandGesture.OTHER


def model(classes: list[str], favour: int, strength: float) -> GestureModel:
    """A one-layer model whose logits favour one class by ``strength`` for every hand."""
    n = hand_features(HAND).shape[1]
    w = np.zeros((n, len(classes)), dtype=np.float32)
    b = np.zeros(len(classes), dtype=np.float32)
    b[favour] = strength
    return GestureModel([(w, b)], np.zeros(n, np.float32), np.ones(n, np.float32), classes)


def test_predictions_need_confidence_and_more_for_a_rude_gesture() -> None:
    classes = ["middle_finger", "no_gesture", "palm"]
    # softmax with logit gap g over 3 classes: p = e^g / (e^g + 2)
    sure_palm = model(classes, 2, 3.0).predict(HAND[0], 16 / 9)
    assert sure_palm.name == "palm"
    assert sure_palm.gesture == HandGesture.OPEN_PALM
    assert sure_palm.confidence == pytest.approx(np.e**3 / (np.e**3 + 2), rel=1e-5)
    weak_rude = model(classes, 0, 2.0).predict(HAND[0], 16 / 9)  # p = 0.79
    assert weak_rude.name == "middle_finger"
    assert weak_rude.gesture == HandGesture.OTHER  # under middle_finger_confidence
    assert model(classes, 0, 3.0).predict(HAND[0], 16 / 9).gesture == HandGesture.MIDDLE_FINGER
    unsure = model(classes, 2, 0.5).predict(HAND[0], 16 / 9)
    assert unsure.gesture == HandGesture.OTHER  # under min_confidence


def test_a_hand_and_its_mirror_get_the_same_probabilities() -> None:
    n = hand_features(HAND).shape[1]
    w1 = RNG.normal(0, 1, (n, 8)).astype(np.float32)
    w2 = RNG.normal(0, 1, (8, 3)).astype(np.float32)
    net = GestureModel(
        [(w1, np.zeros(8, np.float32)), (w2, np.zeros(3, np.float32))],
        np.zeros(n, np.float32),
        np.ones(n, np.float32),
        ["a", "b", "c"],
    )
    probs = net.probabilities(HAND)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(net.probabilities(mirror(HAND)), probs, rtol=1e-5)


def test_a_model_needs_one_output_per_class() -> None:
    with pytest.raises(ValueError, match="one output per class"):
        GestureModel(
            [(np.zeros((62, 3), np.float32), np.zeros(3, np.float32))],
            np.zeros(62, np.float32),
            np.ones(62, np.float32),
            ["a", "b"],
        )


def test_the_saved_model_loads_back(tmp_path: Path) -> None:
    train_gestures = pytest.importorskip("scripts.train_gestures")
    original = model(["middle_finger", "no_gesture", "palm"], 2, 3.0)
    original = GestureModel(original.weights, original.mean, original.std, original.classes, temperature=1.7)
    path = tmp_path / "gestures.npz"
    train_gestures.save(original, path)
    loaded = GestureModel.load(path, LearnedGestureThresholds(min_confidence=0.5))
    assert loaded.classes == original.classes
    assert loaded.temperature == pytest.approx(1.7)
    assert loaded.thresholds.min_confidence == 0.5
    np.testing.assert_allclose(loaded.probabilities(HAND), original.probabilities(HAND), rtol=1e-6)
