from collections.abc import Sequence
from dataclasses import replace

import structlog

from backend.activity.heuristic import HeuristicActivityClassifier
from backend.activity.model import TemporalModelClassifier
from backend.activity.smoothing import DwellSmoother
from backend.config import Settings
from backend.core.protocols import ActivityClassifier
from backend.core.types import ActivityLabel, ActivityPrediction, FusedFeatures


class HybridActivityClassifier:
    name = "hybrid-v1"

    def __init__(
        self, heuristic: ActivityClassifier, model: ActivityClassifier | None, threshold: float
    ) -> None:
        self.heuristic = heuristic
        self.model = model
        self.threshold = threshold
        self.window_size = max(heuristic.window_size, model.window_size if model else 0)
        self.stride = heuristic.stride
        self._previous: ActivityLabel | None = None

    def predict(self, window: Sequence[FusedFeatures]) -> ActivityPrediction:
        prediction = self.heuristic.predict(window[-self.heuristic.window_size :])
        if prediction.label not in (ActivityLabel.ABSENT, ActivityLabel.MULTIPLE_PEOPLE):
            if self.model is not None:
                learned = self.model.predict(window[-self.model.window_size :])
                if learned.confidence >= self.threshold and learned.label not in (
                    ActivityLabel.ABSENT,
                    ActivityLabel.MULTIPLE_PEOPLE,
                ):
                    prediction = learned
            if (
                self._previous is not None
                and self._previous != prediction.label
                and self._previous not in (ActivityLabel.ABSENT, ActivityLabel.MULTIPLE_PEOPLE)
                and prediction.confidence < self.threshold
            ):
                prediction = replace(
                    prediction,
                    label=self._previous,
                    confidence=prediction.probabilities.get(self._previous, 0.0),
                )
        changed = self._previous is not None and self._previous != prediction.label
        self._previous = prediction.label
        return replace(prediction, changed=changed)


def build_classifier(settings: Settings) -> ActivityClassifier:
    """The deployed classifier: heuristic or hybrid, behind minimum-dwell smoothing."""
    return DwellSmoother(_build_raw(settings))


def _build_raw(settings: Settings) -> ActivityClassifier:
    heuristic = HeuristicActivityClassifier(settings.activity_window_frames, settings.activity_stride_frames)
    path = settings.activity_model_path or (settings.models_dir / "activity_gru_loco.pt")
    if not path.is_file():
        if settings.activity_model_path is not None:
            structlog.get_logger().warning("activity_checkpoint_missing", path=str(path))
        return heuristic
    model = TemporalModelClassifier(path)
    metrics = model.loco
    if (
        metrics.get("clips", 0) >= 2
        and metrics.get("predictions", 0) > 0
        and metrics.get("heuristic_version") == heuristic.name
        and metrics.get("window") == heuristic.window_size
        and metrics.get("stride") == heuristic.stride
        and metrics.get("threshold") == settings.activity_confidence_threshold
        and 0 <= metrics.get("heuristic", 2) < metrics.get("hybrid", -1) <= 1
    ):
        return HybridActivityClassifier(heuristic, model, settings.activity_confidence_threshold)
    return heuristic
