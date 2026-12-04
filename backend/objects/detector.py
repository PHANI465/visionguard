from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
from ultralytics.models.yolo.model import YOLO

from backend.config import Settings
from backend.core.types import BBox, Frame, ObjectClass, ObjectDetection, ObjectsResult
from backend.objects.classes import class_mapping
from backend.objects.region import RegionObjects, RegionRecognizer

# Base weights behind the default Settings.object_model ("yolov8s_480_int8"); see A2-detector-matrix.md.
RECOMMENDED_MODEL = "yolov8s"
RECOMMENDED_SIZE = 480


@dataclass(frozen=True)
class EvidenceHold:
    """Keep phone/book class evidence for a short time after it was last seen.

    Handheld objects are intermittently occluded or motion-blurred; at 5 FPS a one-frame
    miss is not evidence that the object left. Only evidence confirmed on consecutive frames
    is held, so a single-frame false detection is never stretched. Measured on frame timestamps.
    """

    seconds: float = 1.0
    confirm_frames: int = 2
    classes: tuple[ObjectClass, ...] = (ObjectClass.PHONE, ObjectClass.BOOK)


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
        self._hold = EvidenceHold()
        self._last_ts = float("-inf")
        self._seen: dict[ObjectClass, tuple[float, float, int]] = {}  # class -> (timestamp, score, streak)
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

    def _held(
        self, frame: Frame, objects: list[ObjectDetection], scores: dict[ObjectClass, float]
    ) -> dict[ObjectClass, float]:
        """Region scores plus recently seen phone/book evidence (YOLO or region) within the hold."""
        if any(ts > frame.timestamp for ts, _, _ in self._seen.values()):
            self._seen.clear()  # timestamps went backwards: a new stream
        current = dict(scores)
        for obj in objects:
            if obj.confidence >= self._settings.object_confidence:
                current[obj.label] = max(current.get(obj.label, 0.0), obj.confidence)
        held = dict(scores)
        for label in self._hold.classes:
            previous = self._seen.get(label)
            if label in current:
                streak = previous[2] + 1 if previous and previous[0] == self._last_ts else 1
                self._seen[label] = (frame.timestamp, current[label], streak)
            elif previous is not None:
                seen_at, score, streak = previous
                # The hold bridges missing evidence, never contradicting evidence: a frame that
                # positively shows another handheld class (a book, not the phone) ends it.
                contradicted = any(other in current for other in self._hold.classes if other != label)
                if (
                    not contradicted
                    and streak >= self._hold.confirm_frames
                    and frame.timestamp - seen_at <= self._hold.seconds
                ):
                    held[label] = score
        self._last_ts = frame.timestamp
        return held

    def close(self) -> None:
        if self._pool:
            self._pool.shutdown(wait=True)
        self._model = None
        self._region = None
