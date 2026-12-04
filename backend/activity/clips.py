"""Replay cached perception outputs at the live classifier cadence."""

import csv
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from backend.activity.recordings import Recording
from backend.core.protocols import ActivityClassifier, AnomalyScorer
from backend.core.testing import make_fused
from backend.core.types import ActivityLabel, ActivityPrediction, AnomalyResult, FusedFeatures, SeverityLevel

Segment = tuple[float, float, ActivityLabel]


def clip_labels(path: Path) -> dict[str, list[Segment]]:
    clips: dict[str, list[Segment]] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            clips.setdefault(row["file"], []).append(
                (float(row["start_s"]), float(row["end_s"]), ActivityLabel(row["label"]))
            )
    return clips


@dataclass
class ClipScore:
    correct: int = 0
    total: int = 0
    focused_max: SeverityLevel = SeverityLevel.NONE
    predictions: list[tuple[float, ActivityLabel]] = field(default_factory=list)
    events: list[tuple[float, AnomalyResult]] = field(default_factory=list)


def replay(
    record: Recording,
    segments: list[Segment],
    classifier: ActivityClassifier,
    scorer: AnomalyScorer | None = None,
) -> ClipScore:
    result = ClipScore()
    frames: deque[FusedFeatures] = deque(maxlen=classifier.window_size)
    prediction: ActivityPrediction | None = None
    levels = tuple(SeverityLevel)
    for i, signals in enumerate(record.signals()):
        ts = float(record.timestamps[i])
        offset = ts - record.timestamps[0]
        truth = {label for start, end, label in segments if start <= offset < end}
        frame = make_fused(i, ts, signals=signals, vector=record.vectors[i])
        frames.append(frame)
        if (i + 1) % classifier.stride == 0:
            prediction = classifier.predict(list(frames))
            result.predictions.append((offset, prediction.label))
            if truth:
                result.total += 1
                result.correct += prediction.label in truth
        if scorer is not None:
            anomaly = scorer.update(frame, prediction)
            if anomaly.is_event:
                result.events.append((offset, anomaly))
                if ActivityLabel.FOCUSED_WORK in truth and levels.index(anomaly.level) > levels.index(
                    result.focused_max
                ):
                    result.focused_max = anomaly.level
    return result
