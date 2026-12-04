from dataclasses import dataclass

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from backend.config import Settings
from backend.core.types import BBox, FloatArray, Frame
from backend.pose.backend import VideoClock


@dataclass
class Face:
    landmarks: FloatArray
    bbox: BBox
    matrix: FloatArray
    blink: float


@dataclass
class Faces:
    timestamp: float
    width: int
    height: int
    faces: list[Face]


class MediaPipeFaceBackend:
    def __init__(self, settings: Settings) -> None:
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(settings.models_dir / "face_landmarker.task"),
                delegate=python.BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=settings.face_max_faces,
            output_facial_transformation_matrixes=True,
            output_face_blendshapes=True,
        )
        self._task = vision.FaceLandmarker.create_from_options(options)
        self._clock = VideoClock()

    def detect(self, frame: Frame) -> Faces:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.image)
        raw = self._task.detect_for_video(image, self._clock.milliseconds(frame.timestamp))
        faces = []
        for landmarks, matrix, shapes in zip(
            raw.face_landmarks, raw.facial_transformation_matrixes, raw.face_blendshapes, strict=True
        ):
            points = np.array([(p.x, p.y, p.z) for p in landmarks], dtype=np.float32)
            points[:, :2] = points[:, :2].clip(0, 1)
            xy = points[:, :2]
            bbox = BBox(*xy.min(axis=0).tolist(), *xy.max(axis=0).tolist())
            blink = sum(s.score for s in shapes if s.category_name in ("eyeBlinkLeft", "eyeBlinkRight")) / 2
            faces.append(Face(points, bbox, np.asarray(matrix, dtype=np.float32), blink))
        return Faces(frame.timestamp, frame.width, frame.height, faces)

    def close(self) -> None:
        self._task.close()
