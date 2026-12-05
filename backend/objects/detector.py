from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from ultralytics.models.yolo.model import YOLO

from backend.config import Settings
from backend.core.types import BBox, Frame, ObjectClass, ObjectDetection, ObjectsResult
from backend.objects.classes import class_mapping
from backend.objects.region import HandheldHistory, RegionObjects, RegionRecognizer, RegionTarget

# Base weights behind the default Settings.object_model ("yolov8s_480_int8"); see A2-detector-matrix.md.
RECOMMENDED_MODEL = "yolov8s"
RECOMMENDED_SIZE = 480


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
    def __init__(
        self,
        settings: Settings,
        overrides: Mapping[str, ObjectClass | None] | None = None,
        *,
        regional: bool = True,
        tracker: str | Path = "bytetrack.yaml",
    ) -> None:
        self._settings = settings
        self._tracker = str(tracker)
        self._labels = class_mapping(overrides)
        region_dir = settings.models_dir / "clip"
        self._region = (
            RegionRecognizer(region_dir)
            if regional and (region_dir / "camera-prompts.npy").is_file()
            else None
        )
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="region") if self._region else None
        self._last_primary: BBox | None = None
        self._history = HandheldHistory()
        self._model: YOLO | None = YOLO(str(model_path(settings)), task="detect")

    def detect(self, frame: Frame) -> ObjectsResult:
        if self._model is None:
            raise RuntimeError("Detector is closed")
        previous = self._last_primary
        pending = (
            self._pool.submit(self._region.score, frame, previous)
            if previous and self._pool and self._region
            else None
        )
        objects, persons = self._boxes(frame)
        scores: dict[ObjectClass, float] = {}
        prior_scores = pending.result() if pending is not None else {}
        self._last_primary = None
        if self._region is not None and persons:
            primary = max(persons, key=lambda obj: obj.bbox.area)
            self._last_primary = primary.bbox
            scores = (
                prior_scores
                if previous and primary.bbox.iou(previous) >= self._region.thresholds.min_region_iou
                else self._region.score(frame, primary.bbox)
            )
        return RegionObjects(
            frame.sequence, objects, persons, len(persons), self._held(frame, objects, scores)
        )

    def detect_owned(self, frame: Frame, previous: RegionTarget | None) -> RegionObjects:
        """Score the previous primary ROI in parallel with YOLO, then verify its current owner."""
        pending = self._pool.submit(self.score_region, frame, previous) if self._pool and previous else None
        objects, persons = self._boxes(frame)
        prior_scores = pending.result() if pending is not None else {}
        if not persons or self._region is None:
            return RegionObjects(frame.sequence, objects, persons, len(persons))
        target = None
        if previous is not None:
            target = max(
                persons,
                key=lambda person: (
                    previous.track_id is not None and person.track_id == previous.track_id,
                    person.bbox.iou(previous.bbox),
                ),
            )
            if target.bbox.iou(previous.bbox) < self._region.thresholds.min_region_iou and (
                previous.track_id is None or target.track_id != previous.track_id
            ):
                target = None
        selected = target if target is not None else max(persons, key=lambda person: person.bbox.area)
        region_target = RegionTarget(
            selected.bbox, selected.track_id, previous.person_id if target is not None and previous else None
        )
        scores = (
            prior_scores
            if pending is not None
            and previous is not None
            and selected.bbox.iou(previous.bbox) >= self._region.thresholds.min_region_iou
            else self.score_region(frame, region_target)
        )
        return RegionObjects(frame.sequence, objects, persons, len(persons), scores, region_target)

    def score_region(self, frame: Frame, target: RegionTarget) -> dict[ObjectClass, float]:
        return self._region.score(frame, target.bbox, owner=target.owner) if self._region is not None else {}

    def _boxes(self, frame: Frame) -> tuple[list[ObjectDetection], list[ObjectDetection]]:
        if self._model is None:
            raise RuntimeError("Detector is closed")
        # Ultralytics interprets a NumPy input as BGR.
        image = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
        result = self._model.track(
            image,
            persist=True,
            tracker=self._tracker,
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
        return objects, persons

    def _held(
        self, frame: Frame, objects: list[ObjectDetection], scores: dict[ObjectClass, float]
    ) -> dict[ObjectClass, float]:
        current = dict(scores)
        for obj in objects:
            if obj.confidence >= self._settings.object_confidence:
                current[obj.label] = max(current.get(obj.label, 0.0), obj.confidence)
        visible = self._history.update(frame.timestamp, {0: current})[0]
        return scores | {label: score for label, score in visible.items() if label not in current}

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown(wait=True)
        self._model = None
        self._region = None
