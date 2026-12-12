from typing import Protocol

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from backend.config import Settings
from backend.core.types import BBox, Frame, HandObservation
from backend.hands.gestures import classify, fingers
from backend.hands.learned import GestureModel, GesturePrediction, Points
from backend.pose.backend import VideoClock


class GesturePredictor(Protocol):
    def predict(self, landmarks: Points, aspect: float) -> GesturePrediction: ...


class MediaPipeHandBackend:
    """MediaPipe Hand Landmarker (21 points per hand) on CPU, with the static gesture: from the
    HaGRIDv2-trained MLP when ``models/hand_gestures.npz`` exists, else from the joint-angle
    rules. ``gestures``, when given, is the learned model already selected and loaded by the
    caller (staging release control, ``backend.model_release.runtime``) and replaces that
    selection; None keeps it unchanged."""

    def __init__(self, settings: Settings, *, gestures: GesturePredictor | None = None) -> None:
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
        self._gestures: GesturePredictor | None = gestures
        if gestures is None:
            path = settings.models_dir / "hand_gestures.npz"
            self._gestures = (
                GestureModel.load(path) if settings.hand_gesture_model and path.is_file() else None
            )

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
            height, width = frame.image.shape[:2]
            gesture = (
                self._gestures.predict(points, width / height).gesture
                if self._gestures is not None
                else classify(shape)
            )
            hands.append(
                HandObservation(
                    landmarks=points,
                    world=metres,
                    side=(handedness[0].category_name or "").lower(),
                    score=float(handedness[0].score or 0.0),
                    bbox=BBox(*xy.min(axis=0).tolist(), *xy.max(axis=0).tolist()),
                    gesture=gesture,
                    fingers_extended=shape.extended,
                    pinched=shape.pinched,
                )
            )
        return hands

    def close(self) -> None:
        self._task.close()
