"""SnapshotStore: blur faces, encode JPEG, write ``snapshots/{session}/{event}.jpg``.

Called on the pipeline thread (synchronous by design).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from backend.core.types import BBox, ImageArray


@dataclass(frozen=True)
class SnapshotOptions:
    jpeg_quality: int = 85
    blur_margin: float = 0.15  # grow each face box by this fraction before blurring
    blur_kernel_fraction: float = 0.5  # kernel size relative to the face box


class FileSnapshotStore:
    def __init__(self, root: Path, blur_faces: Callable[[], bool]) -> None:
        self.root = root
        self.blur_faces = blur_faces  # read per save so /config/retention changes apply immediately

    def save(self, session_id: str, event_id: str, image: ImageArray, face_boxes: Sequence[BBox]) -> str:
        bgr = np.asarray(cv2.cvtColor(np.asarray(image, dtype=np.uint8), cv2.COLOR_RGB2BGR), dtype=np.uint8)
        if self.blur_faces():
            bgr = blur_regions(bgr, face_boxes)
        ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, SnapshotOptions.jpeg_quality])
        if not ok:
            raise ValueError("JPEG encoding failed")
        directory = self.root / str(session_id)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{event_id}.jpg"
        path.write_bytes(jpeg.tobytes())
        return str(path)


def blur_regions(bgr: ImageArray, boxes: Sequence[BBox]) -> ImageArray:
    """Heavy Gaussian blur over each normalized box (grown by a margin), clipped to the image."""
    out = bgr.copy()
    h, w = out.shape[:2]
    m = SnapshotOptions.blur_margin
    for box in boxes:
        bw, bh = box.x2 - box.x1, box.y2 - box.y1
        x1 = int(max(0.0, box.x1 - m * bw) * w)
        y1 = int(max(0.0, box.y1 - m * bh) * h)
        x2 = int(min(1.0, box.x2 + m * bw) * w)
        y2 = int(min(1.0, box.y2 + m * bh) * h)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        k = max(3, int(SnapshotOptions.blur_kernel_fraction * max(x2 - x1, y2 - y1)) | 1)
        out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (k, k), 0)
    return out
