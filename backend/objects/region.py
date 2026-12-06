"""Zero-shot recognition of partially visible objects in the primary person's near field.

Region classification supplies class evidence only. Its crop is not an object box.
"""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from backend.core.types import BBox, Frame, ImageArray, ObjectClass, ObjectsResult
from backend.objects.lenses import camera_patch


@dataclass(frozen=True)
class RegionTarget:
    bbox: BBox
    track_id: int | None
    person_id: int | None = None

    @property
    def owner(self) -> Hashable:
        if self.person_id is not None:
            return ("person", self.person_id)
        return ("track", self.track_id) if self.track_id is not None else self.bbox


@dataclass(slots=True)
class RegionObjects(ObjectsResult):
    visible_scores: dict[ObjectClass, float] = field(default_factory=dict)
    region_target: RegionTarget | None = None


@dataclass(frozen=True)
class EvidenceHold:
    # A2 retains two consecutive detections across short motion/occlusion dropouts.
    seconds: float = 1.0
    confirm_frames: int = 2
    classes: tuple[ObjectClass, ...] = (ObjectClass.PHONE, ObjectClass.BOOK)


class HandheldHistory:
    """Timestamped confirmation and hold scoped to a supplied owner key."""

    def __init__(self, hold: EvidenceHold = EvidenceHold()) -> None:
        self.hold = hold
        self._last = float("-inf")
        self._seen: dict[tuple[Hashable, ObjectClass], tuple[float, float, int]] = {}

    def promote(self, tentative: Hashable, confirmed: Hashable) -> None:
        for label in self.hold.classes:
            prior = self._seen.pop((tentative, label), None)
            if prior is not None:
                self._seen.setdefault((confirmed, label), prior)

    def update(
        self,
        ts: float,
        current: Mapping[Hashable, dict[ObjectClass, float]],
    ) -> dict[Hashable, dict[ObjectClass, float]]:
        self._seen = {
            key: value for key, value in self._seen.items() if 0 <= ts - value[0] <= self.hold.seconds
        }
        held: dict[Hashable, dict[ObjectClass, float]] = {}
        for owner, scores in current.items():
            visible = held[owner] = scores.copy()
            for label in self.hold.classes:
                key = (owner, label)
                prior = self._seen.get(key)
                if label in scores:
                    streak = prior[2] + 1 if prior and prior[0] == self._last else 1
                    self._seen[key] = (ts, scores[label], streak)
                elif (
                    prior
                    and prior[2] >= self.hold.confirm_frames
                    and not any(other != label and other in scores for other in self.hold.classes)
                ):
                    visible[label] = prior[1]
        self._last = ts
        return held


# Fixed vocabulary with explicit alternatives for empty hands and common desk objects.
PROMPTS = (
    ("a photo of a mobile phone", "the back of a smartphone"),
    ("an open book with pages", "a photo of a book"),
    ("a person wearing a shirt",),
    ("a person sitting at a desk",),
    ("an empty room with furniture",),
    ("hands on a keyboard",),
    ("a video game controller",),
    ("a remote control",),
    ("a desktop screen",),
    ("a coffee cup",),
    ("a sheet of paper",),
)


PATCH_PROMPTS = (
    ("the rear camera lenses on a smartphone", "a close up of the cameras on the back of a phone"),
    ("buttons on a shirt",),
    ("a pattern on fabric",),
    ("a face",),
    ("a keyboard",),
    ("furniture",),
    ("a remote control",),
    ("an empty hand",),
)


@dataclass(frozen=True)
class RegionSettings:
    # Region crop: the class must be the most likely prompt group and hold at least half
    # the probability mass. Magnified camera patches are smaller and noisier: stricter.
    minimum_posterior: float = 0.5
    patch_posterior: float = 0.65
    torso_start: float = 0.45
    horizontal_margin: float = 0.15
    below_person: float = 0.4
    temperature_inverse: float = 100.0
    input_size: int = 224
    min_region_iou: float = 0.7
    reuse_seconds: float = 0.60
    max_mean_pixel_change: float = 5.0


@lru_cache(maxsize=2)
def _encoder(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class RegionRecognizer:
    def __init__(self, directory: Path, thresholds: RegionSettings = RegionSettings()) -> None:
        self.thresholds = thresholds
        self._at = float("-inf")
        self._previous: ImageArray | None = None
        self._owner: Hashable | None = None
        self._scores: dict[ObjectClass, float] = {}
        self._mean = np.asarray([0.48145466, 0.4578275, 0.40821073], np.float32)
        self._std = np.asarray([0.26862954, 0.26130258, 0.27577711], np.float32)
        self._model = _encoder(directory / "vision_model_quantized.onnx")
        self._text = np.load(directory / "prompts.npy", allow_pickle=False)
        self._patch_text = np.load(directory / "camera-prompts.npy", allow_pickle=False)

    def score(self, frame: Frame, person: BBox, *, owner: Hashable | None = None) -> dict[ObjectClass, float]:
        t = self.thresholds
        left = max(0, int((person.x1 - person.width * t.horizontal_margin) * frame.width))
        right = min(frame.width, round((person.x2 + person.width * t.horizontal_margin) * frame.width))
        top = max(0, int((person.y1 + person.height * t.torso_start) * frame.height))
        bottom = min(frame.height, round((person.y2 + person.height * t.below_person) * frame.height))
        if right <= left or bottom <= top:
            return {}
        crop = frame.image[top:bottom, left:right]
        thumbnail = np.asarray(cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA), dtype=np.uint8)
        if (
            0 <= frame.timestamp - self._at < t.reuse_seconds
            and owner == self._owner
            and self._previous is not None
            and cv2.absdiff(self._previous, thumbnail).mean() <= t.max_mean_pixel_change
        ):
            return self._scores.copy()
        self._scores = self._recognize(crop)
        self._previous, self._at, self._owner = thumbnail, frame.timestamp, owner
        return self._scores.copy()

    def _recognize(self, crop: ImageArray) -> dict[ObjectClass, float]:
        # The rear camera array can occupy only a few pixels on the torso. A geometric
        # proposal only selects where to look; CLIP must confirm the magnified patch.
        patch = camera_patch(crop)
        if patch is not None:
            score = self._classify(
                patch, self._patch_text, (ObjectClass.PHONE,), self.thresholds.patch_posterior
            )
            if ObjectClass.PHONE in score:
                return score
        return self._classify(
            crop, self._text, (ObjectClass.PHONE, ObjectClass.BOOK), self.thresholds.minimum_posterior
        )

    def _classify(
        self,
        crop: ImageArray,
        text: np.ndarray[tuple[int, ...], np.dtype[np.float32]],
        labels: tuple[ObjectClass, ...],
        minimum: float,
    ) -> dict[ObjectClass, float]:
        t = self.thresholds
        pixels = cv2.resize(crop, (t.input_size, t.input_size), interpolation=cv2.INTER_AREA).astype(
            np.float32
        )
        tensor = ((pixels / 255 - self._mean) / self._std).transpose(2, 0, 1)[None]
        embedding = np.asarray(self._model.run(["image_embeds"], {"pixel_values": tensor})[0]).ravel()
        logits = text @ (embedding / np.linalg.norm(embedding)) * t.temperature_inverse
        weights = np.exp(logits - logits.max())
        probabilities = weights / weights.sum()
        best = int(probabilities.argmax())
        if best < len(labels) and probabilities[best] >= minimum:
            return {labels[best]: float(probabilities[best])}
        return {}
