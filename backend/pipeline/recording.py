"""Opt-in session recording (W4 P2): the raw frames the pipeline saw, as a browser-playable MP4.

Frames arrive at an uneven rate, so the recorder writes a constant-rate video and repeats the last
frame to fill gaps. Video second ``t`` is then frame time ``started_ts + t`` plus any gaps longer
than ``max_fill_s``, which are cut and listed in the sidecar. Durations use frame timestamps.

Files: ``<dir>/<session>.mp4`` and ``<dir>/<session>.json`` (the sidecar, written on close). A
recording exists for the API only once its sidecar does: an MP4 is not playable before
``release()`` writes its index.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import UUID

import cv2
import numpy as np
import structlog

from backend.core.types import Frame, ImageArray

log = structlog.get_logger()


@dataclass(frozen=True)
class RecordingOptions:
    # A gap longer than this (webcam reconnect, browser tab hidden) is cut, not filled with copies.
    max_fill_s: float = 30.0


@dataclass(frozen=True)
class RecordingGap:
    at_s: float  # video time of the first frame after the gap
    skipped_s: float  # frame time removed from the video at that point


@dataclass(frozen=True)
class RecordingInfo:
    started_ts: float  # frame timestamp shown at video time 0
    fps: float
    frames: int
    width: int
    height: int
    codec: str
    gaps: list[RecordingGap] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return self.frames / self.fps

    def video_time(self, ts: float) -> float:
        """Video seconds at which frame time ``ts`` is shown (clamped at the cut gaps)."""
        t = ts - self.started_ts
        for gap in self.gaps:
            if t >= gap.at_s + gap.skipped_s:
                t -= gap.skipped_s
            elif t > gap.at_s:
                return gap.at_s
        return max(t, 0.0)


# H.264 first (browsers play it). On Windows the Media Foundation backend encodes it; OpenCV's
# FFMPEG backend needs an external openh264 DLL. mp4v is the last resort: valid MP4, but most
# browsers won't play it, so the review page offers a download instead.
_CODECS: tuple[tuple[int, str], ...] = (
    (cv2.CAP_MSMF, "avc1"),
    (cv2.CAP_FFMPEG, "avc1"),
    (cv2.CAP_ANY, "mp4v"),
)


def recording_paths(directory: Path, session_id: UUID | str) -> tuple[Path, Path]:
    return directory / f"{session_id}.mp4", directory / f"{session_id}.json"


def load_recording(directory: Path, session_id: UUID | str) -> RecordingInfo | None:
    video, sidecar = recording_paths(directory, session_id)
    if not (video.is_file() and sidecar.is_file()):
        return None
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    gaps = [RecordingGap(**gap) for gap in raw.pop("gaps", [])]
    return RecordingInfo(**raw, gaps=gaps)


def remove_recording(directory: Path, session_id: UUID | str) -> None:
    for path in recording_paths(directory, session_id):
        path.unlink(missing_ok=True)


class SessionRecorder:
    """Not thread-safe: call ``write`` and ``close`` from the pipeline thread."""

    def __init__(
        self,
        directory: Path,
        session_id: UUID | str,
        fps: float,
        options: RecordingOptions = RecordingOptions(),
    ) -> None:
        self.video_path, self.sidecar_path = recording_paths(directory, session_id)
        self.fps = fps
        self.options = options
        self._writer: cv2.VideoWriter | None = None
        self._codec = ""
        self._size = (0, 0)
        self._started: float | None = None
        self._skipped = 0.0
        self._frames = 0
        self._gaps: list[RecordingGap] = []
        self._last: ImageArray | None = None

    @property
    def frames(self) -> int:
        return self._frames

    def _open(self, width: int, height: int) -> cv2.VideoWriter:
        self.video_path.parent.mkdir(parents=True, exist_ok=True)
        for backend, codec in _CODECS:
            writer = cv2.VideoWriter(
                str(self.video_path), backend, cv2.VideoWriter.fourcc(*codec), self.fps, (width, height)
            )
            if writer.isOpened():
                self._codec = codec
                return writer
            writer.release()
        raise RuntimeError(f"No MP4 encoder could open {self.video_path}")

    def write(self, frame: Frame) -> None:
        if self._writer is None or self._started is None:
            self._size = (frame.width, frame.height)
            self._writer = self._open(*self._size)
            self._started = frame.timestamp
        bgr = cv2.cvtColor(np.asarray(frame.image, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        if (frame.width, frame.height) != self._size:
            bgr = cv2.resize(bgr, self._size, interpolation=cv2.INTER_AREA)
        video_t = frame.timestamp - self._started - self._skipped
        held = self._frames / self.fps  # video time already written
        if self._last is not None and video_t - held > self.options.max_fill_s:
            skipped = video_t - held
            self._gaps.append(RecordingGap(round(held, 3), round(skipped, 3)))
            self._skipped += skipped
            video_t = held
        due = round(video_t * self.fps) + 1  # frames once this one sits in its nearest slot
        if self._last is not None:
            for _ in range(max(0, due - self._frames - 1)):
                self._writer.write(self._last)  # the previous frame stays on screen until now
                self._frames += 1
        if due > self._frames:
            self._writer.write(bgr)
            self._frames += 1
        self._last = np.asarray(bgr, dtype=np.uint8)

    def close(self) -> RecordingInfo | None:
        if self._writer is None or self._started is None:
            return None
        self._writer.release()
        self._writer = None
        info = RecordingInfo(
            started_ts=self._started,
            fps=self.fps,
            frames=self._frames,
            width=self._size[0],
            height=self._size[1],
            codec=self._codec,
            gaps=self._gaps,
        )
        self.sidecar_path.write_text(json.dumps(asdict(info)), encoding="utf-8")
        log.info(
            "recording_saved",
            path=str(self.video_path),
            frames=info.frames,
            duration_s=round(info.duration_s, 1),
            codec=info.codec,
        )
        return info
