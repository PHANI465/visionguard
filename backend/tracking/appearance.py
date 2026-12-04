"""In-memory body appearance, with one bounded background job per session."""

from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from backend.core.types import BBox, FloatArray, Frame, ImageArray


class AppearanceEmbedder(Protocol):
    def embed(self, crop: ImageArray) -> FloatArray: ...


def unit(vector: FloatArray) -> FloatArray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm else vector


def body_crop(frame: Frame, box: BBox) -> ImageArray:
    # Exclude the top of the box so identification emphasizes clothing rather than the face.
    left, right = (round(np.clip(x, 0, 1) * frame.width) for x in (box.x1, box.x2))
    top, bottom = (
        round(np.clip(y, 0, 1) * frame.height)
        for y in (box.y1 + 0.27 * box.height, box.y1 + 0.87 * box.height)
    )
    return frame.image[top:bottom, left:right]


class HistogramEmbedder:
    def embed(self, crop: ImageArray) -> FloatArray:
        hsv = cv2.cvtColor(cv2.resize(crop, (48, 64)), cv2.COLOR_RGB2HSV)
        parts: list[FloatArray] = []
        for patch in np.array_split(hsv, 2):
            hue = cv2.calcHist([patch], [0, 1], None, [12, 8], [0, 180, 0, 256])
            value = cv2.calcHist([patch], [2], None, [16], [0, 256])
            parts.extend(
                (
                    unit(np.asarray(hue, dtype=np.float32).ravel()),
                    unit(np.asarray(value, dtype=np.float32).ravel()),
                )
            )
        return unit(np.concatenate(parts).astype(np.float32, copy=False))


class OnnxEmbedder:
    """Evaluate CLIP or an explicitly supplied ImageNet-only OSNet feature export."""

    def __init__(self, path: Path, *, clip: bool) -> None:
        import onnxruntime as ort

        self._clip = clip
        if not path.is_file():
            raise FileNotFoundError(path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def embed(self, crop: ImageArray) -> FloatArray:
        if self._clip:
            height, width = crop.shape[:2]
            side = min(height, width)
            top, left = (height - side) // 2, (width - side) // 2
            crop = crop[top : top + side, left : left + side]
        size = (224, 224) if self._clip else (128, 256)
        mean = (0.48145466, 0.4578275, 0.40821073) if self._clip else (0.485, 0.456, 0.406)
        std = (0.26862954, 0.26130258, 0.27577711) if self._clip else (0.229, 0.224, 0.225)
        pixels = np.asarray(cv2.resize(crop, size, interpolation=cv2.INTER_CUBIC), dtype=np.float32) / 255
        tensor = ((pixels - np.array(mean, np.float32)) / np.array(std, np.float32)).transpose(2, 0, 1)
        inputs = {self._session.get_inputs()[0].name: np.ascontiguousarray(tensor[None])}
        outputs = ["image_embeds"] if self._clip else None
        return unit(np.asarray(self._session.run(outputs, inputs)[0], dtype=np.float32).ravel())


class AppearanceWorker:
    def __init__(self, embedder: AppearanceEmbedder) -> None:
        self._embedder = embedder
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="appearance")
        self._pending: Future[dict[int, FloatArray]] | None = None

    def _embed(self, frame: Frame, boxes: Mapping[int, BBox]) -> dict[int, FloatArray]:
        result = {}
        for key, box in boxes.items():
            crop = body_crop(frame, box)
            if crop.size:
                vector = unit(self._embedder.embed(crop))
                if vector.size and np.isfinite(vector).all() and np.any(vector):
                    result[key] = vector
        return result

    def submit(self, frame: Frame, boxes: Mapping[int, BBox]) -> bool:
        if self._pending is not None or not boxes:
            return False
        self._pending = self._pool.submit(self._embed, frame, boxes)
        return True

    def poll(self) -> dict[int, FloatArray]:
        pending = self._pending
        if pending is None or not pending.done():
            return {}
        self._pending = None
        return pending.result()

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._pending = None
