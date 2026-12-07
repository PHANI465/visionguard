"""Learned hand gestures: a small MLP on hand landmark shape, trained on HaGRIDv2 (P3).

HaGRIDv2 (CC BY-SA 4.0) labels 1.3M hands with 33 gestures plus ``no_gesture`` and ships
MediaPipe image landmarks for each hand, so the classifier trains on the same landmarks the
live hand landmarker produces, with no images. ``scripts/train_gestures.py`` trains it and
writes ``models/hand_gestures.npz``. Without that file the rule classifier in
``backend.hands.gestures`` is used.

Features use only the 2D image landmarks, in pixel proportions (x scaled by the frame aspect):
wrist at the origin, the wrist to middle-knuckle axis pointing up, the palm length as the unit.
Then joint angles and fingertip gaps. A hand and its mirror image give the same gesture, so
inference averages both, which also makes left and right hands alike.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from backend.core.types import FloatArray, HandGesture

WRIST, MIDDLE_MCP, THUMB_TIP = 0, 9, 4
CHAINS = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
TIPS = (8, 12, 16, 20)

Points = npt.NDArray[np.floating[Any]]  # (N, 21, 2) landmarks, any float precision

# Training classes: HaGRIDv2's, with the upside-down variants merged into the upright ones
# (the features are rotation-normalized, so they cannot tell them apart).
MERGED = {"peace_inverted": "peace", "stop_inverted": "stop", "two_up_inverted": "two_up"}

# Training class -> the HandGesture the signals and the overlay use.
TO_GESTURE: dict[str, HandGesture] = {
    "palm": HandGesture.OPEN_PALM,
    "stop": HandGesture.OPEN_PALM,
    "four": HandGesture.OPEN_PALM,
    "fist": HandGesture.FIST,
    "one": HandGesture.POINT,
    "point": HandGesture.POINT,
    "peace": HandGesture.PEACE,
    "two_up": HandGesture.PEACE,
    "like": HandGesture.THUMB,
    "dislike": HandGesture.THUMB,
    "middle_finger": HandGesture.MIDDLE_FINGER,
    "ok": HandGesture.PINCH,
}


def gesture_for(name: str) -> HandGesture:
    return TO_GESTURE.get(name, HandGesture.OTHER)


def _rotate_upright(points: Points) -> Points:
    """(N, 21, 2) -> wrist at 0, wrist->middle knuckle along -y, palm length 1."""
    p = points - points[:, WRIST : WRIST + 1]
    axis = p[:, MIDDLE_MCP]
    size = np.maximum(np.linalg.norm(axis, axis=1), 1e-6)
    ux, uy = axis[:, 0] / size, axis[:, 1] / size
    c, s = -uy, -ux  # the rotation that takes (ux, uy) to (0, -1)
    x = (c[:, None] * p[..., 0] - s[:, None] * p[..., 1]) / size[:, None]
    y = (s[:, None] * p[..., 0] + c[:, None] * p[..., 1]) / size[:, None]
    return np.stack([x, y], axis=-1)


def _joint_angles(p: Points) -> Points:
    """(N, 21, 2) -> (N, 15): the turn at each finger's three joints, in units of pi."""
    out = []
    for chain in CHAINS:
        bones = np.diff(p[:, list(chain)], axis=1)  # (N, 4, 2)
        unit = bones / np.maximum(np.linalg.norm(bones, axis=-1, keepdims=True), 1e-6)
        cos = np.clip((unit[:, :-1] * unit[:, 1:]).sum(axis=-1), -1.0, 1.0)
        out.append(np.arccos(cos) / np.pi)
    return np.concatenate(out, axis=1)


def hand_features(points: Points) -> FloatArray:
    """(N, 21, 2) landmarks in pixel proportions -> (N, 62) features."""
    p = _rotate_upright(np.asarray(points, dtype=np.float64))
    coords = p[:, 1:].reshape(len(p), -1)  # the wrist is always 0
    thumb_gaps = np.stack([np.linalg.norm(p[:, THUMB_TIP] - p[:, tip], axis=-1) for tip in TIPS], axis=1)
    tip_gaps = np.stack([np.linalg.norm(p[:, a] - p[:, b], axis=-1) for a, b in pairwise(TIPS)], axis=1)
    return np.asarray(
        np.concatenate([coords, _joint_angles(p), thumb_gaps, tip_gaps], axis=1), dtype=np.float32
    )


def mirror(points: Points) -> Points:
    flipped = np.array(points, dtype=np.float64, copy=True)
    flipped[..., 0] *= -1
    return flipped


@dataclass(frozen=True)
class LearnedGestureThresholds:
    min_confidence: float = 0.6  # below this the hand is OTHER
    # A rude gesture is reported, so it needs more certainty than the rest.
    middle_finger_confidence: float = 0.8


@dataclass(frozen=True)
class GesturePrediction:
    name: str  # training class, e.g. "call", "no_gesture"
    confidence: float
    gesture: HandGesture


class GestureModel:
    """The trained MLP, run in numpy (weights from ``scripts/train_gestures.py``)."""

    def __init__(
        self,
        weights: list[tuple[FloatArray, FloatArray]],
        mean: FloatArray,
        std: FloatArray,
        classes: list[str],
        temperature: float = 1.0,
        thresholds: LearnedGestureThresholds = LearnedGestureThresholds(),
    ) -> None:
        if not weights or weights[-1][0].shape[1] != len(classes):
            raise ValueError("the last layer must have one output per class")
        self.weights = weights
        self.mean, self.std = mean, std
        self.classes = classes
        self.temperature = temperature
        self.thresholds = thresholds

    @classmethod
    def load(
        cls, path: Path, thresholds: LearnedGestureThresholds = LearnedGestureThresholds()
    ) -> GestureModel:
        with np.load(path, allow_pickle=False) as data:
            layers = int(data["layers"])
            weights = [(data[f"w{i}"], data[f"b{i}"]) for i in range(layers)]
            return cls(
                weights,
                data["mean"],
                data["std"],
                [str(c) for c in data["classes"]],
                float(data["temperature"]),
                thresholds,
            )

    def probabilities(self, points: Points) -> FloatArray:
        """(N, 21, 2) in pixel proportions -> (N, classes), averaged over the hand and its mirror."""
        both = np.concatenate([hand_features(points), hand_features(mirror(points))])
        h = (both - self.mean) / self.std
        for i, (w, b) in enumerate(self.weights):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = np.maximum(h, 0.0)
        z = h / self.temperature
        z = np.exp(z - z.max(axis=1, keepdims=True))
        probs = z / z.sum(axis=1, keepdims=True)
        n = len(points)
        return np.asarray((probs[:n] + probs[n:]) / 2, dtype=np.float32)

    def predict(self, landmarks: Points, aspect: float) -> GesturePrediction:
        """``landmarks``: (21, 2+) normalized image landmarks; ``aspect``: frame width / height."""
        points = np.asarray(landmarks, dtype=np.float64)[None, :, :2].copy()
        points[..., 0] *= aspect
        probs = self.probabilities(points)[0]
        best = int(probs.argmax())
        name, confidence = self.classes[best], float(probs[best])
        gesture = gesture_for(name)
        t = self.thresholds
        needed = t.middle_finger_confidence if gesture == HandGesture.MIDDLE_FINGER else t.min_confidence
        return GesturePrediction(name, confidence, gesture if confidence >= needed else HandGesture.OTHER)
