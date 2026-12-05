"""In-memory perception inputs for offline B3 iteration on the consented clips."""

import hashlib
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from backend.capture.sources import FileSource
from backend.config import Settings
from backend.core.types import BBox, FloatArray, Frame, ObjectClass, ObjectsResult, PersonPose
from backend.gaze.face import Faces, MediaPipeFaceBackend
from backend.objects.detector import YoloObjectDetector
from backend.objects.region import RegionRecognizer
from backend.pose.backend import MediaPipePoseBackend
from backend.tracking.appearance import HistogramEmbedder, body_crop
from backend.tracking.cache import perception_fingerprint

TRACKER = Path(__file__).with_name("bytetrack.yaml")
RegionScores = dict[ObjectClass, float]


@dataclass(slots=True, repr=False)
class TrackerInputs:
    frame: Frame
    poses: list[PersonPose]
    faces: Faces
    objects: ObjectsResult
    legacy_region: RegionScores
    regions: dict[BBox, RegionScores]
    appearance: dict[BBox, FloatArray] = field(repr=False)


@dataclass(slots=True, repr=False)
class InputCache:
    fingerprint: str
    clips: dict[str, list[TrackerInputs]]

    def manifest(self) -> dict[str, object]:
        return {
            "fingerprint": self.fingerprint,
            "frames": {name: len(rows) for name, rows in self.clips.items()},
        }

    def close(self) -> None:
        self.clips.clear()


def capture_clip(path: Path, settings: Settings) -> Iterator[TrackerInputs]:
    """Run each backbone once per frame and retain only its derived outputs."""
    with ExitStack() as stack:
        source = FileSource(str(path), settings.target_fps, settings)
        stack.callback(source.close)
        source.open()
        pose = MediaPipePoseBackend(settings)
        stack.callback(pose.close)
        face = MediaPipeFaceBackend(settings)
        stack.callback(face.close)
        detector = YoloObjectDetector(settings, regional=False, tracker=TRACKER)
        stack.callback(detector.close)
        pool = stack.enter_context(ThreadPoolExecutor(3))
        region_dir = settings.models_dir / "clip"
        legacy = RegionRecognizer(region_dir)
        regions = RegionRecognizer(region_dir)
        hist = HistogramEmbedder()
        prior: BBox | None = None
        prior_boxes: list[BBox] = []
        blank = None
        while (frame := source.read()) is not None:
            pose_job = pool.submit(pose.detect, frame)
            face_job = pool.submit(face.detect, frame)
            object_job = pool.submit(detector.detect, frame)
            legacy_job = pool.submit(legacy.score, frame, prior) if prior is not None else None
            objects = object_job.result()
            boxes = [person.bbox for person in objects.persons]
            largest = max(boxes, key=lambda box: box.area, default=None)
            legacy_scores: RegionScores = {}
            scores: dict[BBox, RegionScores] = {}
            if legacy_job is not None and prior is not None:
                scores[prior] = legacy_job.result()
            if largest is not None:
                if prior is not None and largest.iou(prior) >= legacy.thresholds.min_region_iou:
                    legacy_scores = scores[prior]
                else:
                    legacy_scores = legacy.score(frame, largest)
                    scores[largest] = legacy_scores
            for box in dict.fromkeys([*boxes, *prior_boxes]):
                if box not in scores and (
                    box in boxes
                    or any(box.iou(current) >= regions.thresholds.min_region_iou for current in boxes)
                ):
                    scores[box] = regions.score(frame, box)
            appearance = {}
            for box in boxes:
                crop = body_crop(frame, box)
                if crop.size:
                    appearance[box] = hist.embed(crop)
            if blank is None or blank.shape != frame.image.shape:
                blank = np.zeros_like(frame.image)
            metadata = Frame(blank, frame.timestamp, frame.source_id, frame.sequence)
            raw = ObjectsResult(frame.sequence, objects.detections, objects.persons, objects.person_count)
            yield TrackerInputs(
                metadata, pose_job.result(), face_job.result(), raw, legacy_scores, scores, appearance
            )
            prior, prior_boxes = largest, boxes


def capture_inputs(paths: list[Path], settings: Settings) -> InputCache:
    sources = [(path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    identity = json.dumps([perception_fingerprint(settings), sources]).encode()
    cache = InputCache(hashlib.sha256(identity).hexdigest(), {})
    for path in paths:
        frames = list(capture_clip(path, settings))
        if not frames:
            raise ValueError(f"{path.name}: no decoded frames")
        cache.clips[path.name] = frames
        print(f"Cached {path.name} ({len(frames)} frames)", flush=True)
    return cache
