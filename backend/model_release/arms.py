"""The things being compared, each scoring a whole cohort: the learned MLP through the
existing ``GestureModel`` loader, and the joint-angle rules as a reference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from backend.core.types import HandGesture
from backend.hands import gestures as rules_module
from backend.hands import learned as learned_module
from backend.hands.gestures import GestureThresholds, classify, fingers
from backend.hands.learned import GestureModel, LearnedGestureThresholds, gesture_for
from backend.model_release.cohort import Cohort
from backend.model_release.spec import canonical_digest, file_digest, text_digest

BATCH = 100_000
LIVE_THRESHOLDS = LearnedGestureThresholds()  # what MediaPipeHandBackend loads the model with


@dataclass(frozen=True)
class Predictions:
    gestures: tuple[HandGesture, ...]
    abstained: npt.NDArray[np.bool_]  # top class maps to a gesture, but below its threshold
    fallback: npt.NDArray[np.bool_]  # scored by the rules because the learned model was absent
    # The arm produced no valid output for the case (non-finite probabilities). The case keeps
    # its place, scored as "other", and is counted: it is never dropped from one arm only.
    failed: npt.NDArray[np.bool_] | None = None

    @property
    def failures(self) -> int:
        return 0 if self.failed is None else int(self.failed.sum())


class Arm(Protocol):
    name: str

    def identity(self) -> dict[str, object]: ...
    def predict(self, cohort: Cohort) -> Predictions: ...


class LearnedArm:
    """``models/hand_gestures.npz`` (or any file in that format), loaded by ``GestureModel.load``,
    exactly as ``backend.hands.backend.MediaPipeHandBackend`` loads it."""

    def __init__(
        self,
        path: Path,
        name: str = "learned",
        thresholds: LearnedGestureThresholds = LIVE_THRESHOLDS,
    ) -> None:
        self.name = name
        self.path = path
        self.model = GestureModel.load(path, thresholds)

    def identity(self) -> dict[str, object]:
        m = self.model
        return {
            "kind": "learned",
            "artifact_name": self.path.name,
            "artifact_sha256": file_digest(self.path),
            "artifact_bytes": self.path.stat().st_size,
            "loader": "backend.hands.learned.GestureModel.load",
            "loader_source_sha256": text_digest(Path(learned_module.__file__)),
            "classes": len(m.classes),
            "classes_sha256": canonical_digest(m.classes),
            "layers": [[int(w.shape[0]), int(w.shape[1])] for w, _ in m.weights],
            "temperature": m.temperature,
            "thresholds": asdict(m.thresholds),
            "thresholds_sha256": canonical_digest(asdict(m.thresholds)),
        }

    def predict(self, cohort: Cohort) -> Predictions:
        """Batched, but the same arithmetic as ``GestureModel.predict`` per hand."""
        m, t = self.model, self.model.thresholds
        points = cohort.points.astype(np.float64)
        points[..., 0] *= cohort.aspects.astype(np.float64)[:, None]
        probs = (
            np.concatenate([m.probabilities(points[i : i + BATCH]) for i in range(0, len(points), BATCH)])
            if len(points)
            else np.zeros((0, len(m.classes)), dtype=np.float32)
        )
        failed = ~np.isfinite(probs).all(axis=1)
        best = np.where(failed, 0, np.nan_to_num(probs, nan=-1.0).argmax(axis=1))
        gestures, abstained = [], np.zeros(len(points), dtype=bool)
        for i, (b, row) in enumerate(zip(best, probs, strict=True)):
            if failed[i]:
                gestures.append(HandGesture.OTHER)
                continue
            g = gesture_for(m.classes[int(b)])
            need = t.middle_finger_confidence if g == HandGesture.MIDDLE_FINGER else t.min_confidence
            if float(row[b]) >= need:
                gestures.append(g)
            else:
                gestures.append(HandGesture.OTHER)
                abstained[i] = g != HandGesture.OTHER
        return Predictions(tuple(gestures), abstained, np.zeros(len(points), dtype=bool), failed)


class RulesArm:
    """The joint-angle rules (``backend.hands.gestures``) on 3D world landmarks, as live."""

    name = "rules"

    def identity(self) -> dict[str, object]:
        return {
            "kind": "rules",
            "artifact_name": "rules:joint-angle",
            "source_sha256": text_digest(Path(rules_module.__file__)),
            "thresholds": asdict(GestureThresholds()),
        }

    def predict(self, cohort: Cohort) -> Predictions:
        if cohort.world is None:
            raise ValueError(
                f"the rules need 3D world landmarks, which cohort {cohort.cohort_id} does not have"
            )
        gestures = tuple(classify(fingers(w)) for w in cohort.world)
        none = np.zeros(len(cohort), dtype=bool)
        return Predictions(gestures, none, none.copy())
