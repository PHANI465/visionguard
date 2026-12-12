"""Small authored models in the real ``hand_gestures.npz`` format, written by the training
script's own ``save`` so the format under test is the supported one."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from backend.hands.learned import GestureModel
from scripts.train_gestures import save

CLASSES = ["fist", "middle_finger", "no_gesture", "one", "palm", "peace"]
FEATURES = 62

ModelWriter = Callable[..., Path]


@pytest.fixture
def write_model(tmp_path: Path) -> ModelWriter:
    def write(
        name: str = "model.npz", *, seed: int | None = 11, favour: str | None = None, strength: float = 0.0
    ) -> Path:
        """``seed``: a random two-layer MLP. ``favour``: a one-layer model whose logits prefer
        one class by ``strength`` for every hand."""
        if favour is not None:
            w = np.zeros((FEATURES, len(CLASSES)), np.float32)
            b = np.zeros(len(CLASSES), np.float32)
            b[CLASSES.index(favour)] = strength
            weights = [(w, b)]
        else:
            rng = np.random.default_rng(seed)
            weights = [
                (rng.normal(0, 0.5, (FEATURES, 16)).astype(np.float32), np.zeros(16, np.float32)),
                (
                    rng.normal(0, 0.5, (16, len(CLASSES))).astype(np.float32),
                    np.zeros(len(CLASSES), np.float32),
                ),
            ]
        model = GestureModel(
            weights, np.zeros(FEATURES, np.float32), np.ones(FEATURES, np.float32), CLASSES, 1.0
        )
        path = tmp_path / name
        save(model, path)
        return path

    return write
