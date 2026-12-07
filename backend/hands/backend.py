import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from backend.config import Settings
from backend.core.types import BBox, Frame, HandObservation
from backend.hands.gestures import classify, fingers
from backend.pose.backend import VideoClock


class MediaPipeHandBackend:
    """MediaPipe Hand Landmarker (21 points per hand) on CPU, with the static gesture."""

    def __init__(self, settings: Settings) -> None:
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(settings.models_dir / "hand_landmarker.task"),
                delegate=python.BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=settings.hand_max_hands,
        )
        self._task = vision.HandLandmarker.create_from_options(options)
        self._clock = VideoClock()

    def detect(self, frame: Frame) -> list[HandObservation]:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.image)
        raw = self._task.detect_for_video(image, self._clock.milliseconds(frame.timestamp))
        hands = []
        for landmarks, world, handedness in zip(
            raw.hand_landmarks, raw.hand_world_landmarks, raw.handedness, strict=True
        ):
            points = np.array([(p.x, p.y, p.z) for p in landmarks], dtype=np.float32)
            points[:, :2] = points[:, :2].clip(0, 1)
            xy = points[:, :2]
            metres = np.array([(p.x, p.y, p.z) for p in world], dtype=np.float32)
            shape = fingers(metres)
            hands.append(
                HandObservation(
                    landmarks=points,
                    world=metres,
                    side=(handedness[0].category_name or "").lower(),
                    score=float(handedness[0].score or 0.0),
                    bbox=BBox(*xy.min(axis=0).tolist(), *xy.max(axis=0).tolist()),
                    gesture=classify(shape),
                    fingers_extended=shape.extended,
                    pinched=shape.pinched,
                )
            )
        return hands

    def close(self) -> None:
        self._task.close()
