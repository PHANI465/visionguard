from typing import Protocol

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from backend.config import Settings
from backend.core.types import BBox, Frame, PersonPose
from backend.pose.features import THRESHOLDS, primary_score


class PoseBackend(Protocol):
    def detect(self, frame: Frame) -> list[PersonPose]: ...
    def close(self) -> None: ...


class VideoClock:
    """Tasks requires strictly increasing integer milliseconds, even for tied capture timestamps."""

    def __init__(self) -> None:
        self._last = -1

    def milliseconds(self, timestamp: float) -> int:
        self._last = max(self._last + 1, round(1000 * timestamp))
        return self._last


def distinct_poses(persons: list[PersonPose], frame: Frame) -> list[PersonPose]:
    """Suppress duplicate skeletons at the same nose, using the smaller visible head's ear span."""
    kept: list[PersonPose] = []
    heads: list[tuple[float, float, float]] = []
    for person in sorted(persons, key=primary_score, reverse=True):
        head = person.keypoints[[0, 7, 8]]
        if np.min(head[:, 3]) >= THRESHOLDS.visibility:
            nose, left, right = head[:, :2] * (frame.width, frame.height)
            span = float(np.linalg.norm(left - right))
            if any(
                np.hypot(nose[0] - x, nose[1] - y) < THRESHOLDS.duplicate_head_widths * min(span, width)
                for x, y, width in heads
            ):
                continue
            heads.append((nose[0], nose[1], span))
        kept.append(person)
    return kept


class MediaPipePoseBackend:
    def __init__(self, settings: Settings) -> None:
        path = settings.models_dir / f"pose_landmarker_{settings.pose_model}.task"
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(path), delegate=python.BaseOptions.Delegate.CPU
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=settings.pose_max_persons,
        )
        self._task = vision.PoseLandmarker.create_from_options(options)
        self._clock = VideoClock()

    def detect(self, frame: Frame) -> list[PersonPose]:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.image)
        raw = self._task.detect_for_video(image, self._clock.milliseconds(frame.timestamp))
        persons = []
        for landmarks in raw.pose_landmarks:
            points = np.array([(p.x, p.y, p.z, p.visibility) for p in landmarks], dtype=np.float32)
            points[:, :2] = points[:, :2].clip(0, 1)
            xy = points[points[:, 3] >= THRESHOLDS.visibility, :2]
            bbox = None
            if len(xy):
                low, high = xy.min(axis=0), xy.max(axis=0)
                pad = (high - low) * THRESHOLDS.bbox_padding
                bbox = BBox(*np.clip([*(low - pad), *(high + pad)], 0, 1).tolist())
            persons.append(PersonPose(points, bbox, float(points[:, 3].mean())))
        return distinct_poses(persons, frame)

    def close(self) -> None:
        self._task.close()
