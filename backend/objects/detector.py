from collections.abc import Mapping
from pathlib import Path

import cv2
from ultralytics.models.yolo.model import YOLO

from backend.config import Settings
from backend.core.types import BBox, Frame, ObjectClass, ObjectDetection, ObjectsResult
from backend.objects.classes import class_mapping


def model_path(settings: Settings) -> Path:
    stem = settings.models_dir / settings.object_model
    candidates = {
        "openvino": stem.with_name(stem.name + "_openvino_model"),
        "onnx": stem.with_suffix(".onnx"),
        "torch": stem.with_suffix(".pt"),
    }
    for backend, path in candidates.items():
        if settings.object_backend in ("auto", backend) and path.exists():
            return path
    raise FileNotFoundError(f"Missing {settings.object_backend} weights for {stem}")


class YoloObjectDetector:
    def __init__(self, settings: Settings, overrides: Mapping[str, ObjectClass | None] | None = None) -> None:
        self._settings = settings
        self._labels = class_mapping(overrides)
        self._model: YOLO | None = YOLO(str(model_path(settings)), task="detect")

    def detect(self, frame: Frame) -> ObjectsResult:
        if self._model is None:
            raise RuntimeError("Detector is closed")
        # Ultralytics interprets a NumPy input as BGR.
        image = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
        result = self._model.track(
            image,
            persist=True,
            tracker="bytetrack.yaml",
            device="cpu",
            conf=self._settings.object_confidence,
            imgsz=self._settings.object_imgsz,
            verbose=False,
        )[0]
        objects: list[ObjectDetection] = []
        persons: list[ObjectDetection] = []
        boxes = result.boxes
        if boxes is not None:
            ids = boxes.id.tolist() if boxes.id is not None else [None] * len(boxes)
            for xyxy, cls, conf, track_id in zip(
                boxes.xyxyn.clip(0, 1).tolist(), boxes.cls.tolist(), boxes.conf.tolist(), ids, strict=True
            ):
                name = result.names[int(cls)]
                label = self._labels.get(name)
                if label is not None:
                    det = ObjectDetection(
                        label, name, conf, BBox(*xyxy), int(track_id) if track_id is not None else None
                    )
                    (persons if label == ObjectClass.PERSON else objects).append(det)
        return ObjectsResult(frame.sequence, objects, persons, len(persons))

    def close(self) -> None:
        self._model = None
