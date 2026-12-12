"""Authored gesture models for fixture evaluation and staging drills. Test-only, never shipped.

Each is a nearest-centroid classifier written as the single linear layer the supported
artifact format allows: for normalized features z and class centroid c, the logit
c.z - |c|^2 / 2 ranks classes by distance to z. Centroids come from the authored fixture
shapes (``backend.model_release.cohort.SHAPES``), right and left hand. The hand features are
rotation and scale invariant, so these are effectively the fixture's own shapes: the models
prove the release control path, not generalization.

* ``baseline``: the reference fixture model.
* ``candidate-pass``: same centroids, different softmax temperature: new bytes, same decisions.
* ``candidate-degraded``: the middle_finger and peace centroids swapped. It loads, runs and
  scores, and must fail the quality gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from backend.core.types import FloatArray
from backend.hands.learned import GestureModel, hand_features, mirror
from backend.model_release.cohort import SHAPES, Geometry, hand_world
from backend.model_release.schemas import Manifest, Thresholds
from backend.model_release.spec import EvalSpec
from backend.model_release.store import ReleaseStore, register_artifact, write_gesture_npz

MODEL_ID = "gesture-fixture"
# Authored shape -> a HaGRID class name, so the live label map applies unchanged.
FINE = {
    "palm_thumb_out": "palm",
    "palm_thumb_in": "four",
    "fist": "fist",
    "thumb_up": "like",
    "point": "one",
    "peace": "peace",
    "middle_finger": "middle_finger",
    "ok_sign": "ok",
    "ring_pinky": "no_gesture",
    "half_bent": "grip",
}
LIVE_THRESHOLDS = Thresholds(min_confidence=0.6, middle_finger_confidence=0.8)
DECIMALS = 4  # rounding keeps the bytes identical across platforms' last-ulp differences


@dataclass(frozen=True)
class FixtureModel:
    version: str
    temperature: float
    swap: tuple[str, str] | None
    note: str


FIXTURE_MODELS = (
    FixtureModel("baseline-1", 1.0, None, "reference fixture model"),
    FixtureModel("candidate-pass-1", 0.8, None, "same centroids, temperature 0.8: new bytes, same decisions"),
    FixtureModel(
        "candidate-degraded-1",
        1.0,
        ("middle_finger", "peace"),
        "deliberately degraded: middle_finger and peace centroids swapped (test-only)",
    ),
)


def _shape_points() -> tuple[Geometry, list[str]]:
    hands, labels = [], []
    for name, (straight, thumb, half, _) in SHAPES.items():
        xy = hand_world(straight, thumb, half)[:, :2]
        hands += [xy, mirror(xy)]
        labels += [FINE[name], FINE[name]]
    return np.stack(hands), labels


def centroid_model(temperature: float = 1.0, swap: tuple[str, str] | None = None) -> GestureModel:
    points, labels = _shape_points()
    features = hand_features(points).astype(np.float64)
    mean = np.round(features.mean(axis=0), DECIMALS)
    std = np.round(np.maximum(features.std(axis=0), 1e-3), DECIMALS)
    z = (features - mean) / std
    classes = sorted(set(labels))
    centroids = np.stack([z[[lab == c for lab in labels]].mean(axis=0) for c in classes])
    if swap is not None:
        a, b = classes.index(swap[0]), classes.index(swap[1])
        centroids[[a, b]] = centroids[[b, a]]
    w: FloatArray = np.round(centroids.T, DECIMALS).astype(np.float32)
    b_: FloatArray = np.round(-0.5 * (centroids**2).sum(axis=1), DECIMALS).astype(np.float32)
    return GestureModel([(w, b_)], mean.astype(np.float32), std.astype(np.float32), classes, temperature)


def install_fixture_models(store: ReleaseStore, spec: EvalSpec, workdir: Path) -> dict[str, Manifest]:
    """Write and register the three fixture models; idempotent for identical content."""
    workdir.mkdir(parents=True, exist_ok=True)
    out = {}
    for spec_model in FIXTURE_MODELS:
        path = workdir / f"{MODEL_ID}-{spec_model.version}.npz"
        write_gesture_npz(centroid_model(spec_model.temperature, spec_model.swap), path)
        out[spec_model.version] = register_artifact(
            store,
            path,
            MODEL_ID,
            spec_model.version,
            spec,
            LIVE_THRESHOLDS,
            test_only=True,
            provenance={
                "source": "backend/model_release/fixture_models.py (authored, fit on fixture shapes)",
                "note": spec_model.note,
            },
        )
    return out
