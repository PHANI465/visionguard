from collections.abc import Sequence
from dataclasses import replace

import structlog

from backend.activity.heuristic import HeuristicActivityClassifier
from backend.activity.model import TemporalModelClassifier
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
    heuristic = HeuristicActivityClassifier(settings.activity_window_frames, settings.activity_stride_frames)
    model = None
    path = settings.activity_model_path
    if path is not None:
        if path.is_file():
            model = TemporalModelClassifier(path)
        else:
            structlog.get_logger().warning("activity_checkpoint_missing", path=str(path))
    return HybridActivityClassifier(heuristic, model, settings.activity_confidence_threshold)
