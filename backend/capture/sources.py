from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Event, Thread
from uuid import UUID

import cv2
import numpy as np
import structlog

from backend.audio.sources import AudioChunks, FileAudio
from backend.config import Settings
from backend.core.protocols import FrameSource, SourceError
from backend.core.types import FloatArray, Frame, ImageArray, SourceType

log = structlog.get_logger()


@dataclass(frozen=True)
class CaptureLimits:
    initial_backoff: float = 0.5
    max_backoff: float = 8.0
    network_timeout_ms: int = 3000
    seek_stride: int = 60


LIMITS = CaptureLimits()


class _Source:
    source_type: SourceType
    is_live = True
    exhausted = False

    def __init__(self, source_id: str, target_fps: float, settings: Settings) -> None:
        if not math.isfinite(target_fps) or target_fps <= 0 or settings.frame_max_side < 1:
            raise ValueError("target_fps and frame_max_side must be positive")
        self.source_id = source_id
        self.period = 1.0 / target_fps
        self.settings = settings
        self.frames_dropped = 0
        self._sequence = 0

    def _frame(self, bgr: ImageArray, ts: float) -> Frame:
        h, w = bgr.shape[:2]
        scale = self.settings.frame_max_side / max(h, w)
        if scale < 1:
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            bgr = np.asarray(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), dtype=np.uint8)
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        frame = Frame(rgb, ts, self.source_id, self._sequence)
        self._sequence += 1
        return frame


class FileSource(_Source):
    source_type = SourceType.FILE
    is_live = False
    _capture: cv2.VideoCapture | None = None
    _path: Path | None = None
    _audio: FileAudio | None = None
    _audio_failed = False

    def open(self) -> None:
        if self._capture is not None:
            return
        path = Path(self.source_id)
        if not path.is_file() and path == Path(path.name):
            path = self.settings.upload_dir / path
            if not path.is_file():
                try:
                    upload_id = UUID(self.source_id)
                except ValueError:
                    raise SourceError(f"Video does not exist: {path}") from None
                matches = list(self.settings.upload_dir.glob(f"{upload_id}.*"))
                if len(matches) == 1:
                    path = matches[0]
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            cap.release()
            raise SourceError(f"Cannot open video with a valid frame rate: {path}")
        self._capture = cap
        self._path = path
        self._native_fps = fps
        self._opened_ts = time.time()
        self._index = self._sample = 0
        self._last_position = -math.inf
        self.exhausted = False

    def read(self, timeout_s: float = 1.0) -> Frame | None:
        cap = self._capture
        if cap is None:
            raise SourceError("File is closed")
        target = round(self._sample * max(1.0, self.period * self._native_fps))
        if target - self._index >= LIMITS.seek_stride and cap.set(cv2.CAP_PROP_POS_FRAMES, target):
            position_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            self.frames_dropped += max(0, position_index - self._index)
            self._index = position_index
        while self._index < target and cap.grab():
            self._index += 1
            self.frames_dropped += 1
        ok, image = cap.read()
        if not ok:
            self.exhausted = True
            return None
        # Prefer presentation time for variable-rate video. Some codecs report zero throughout.
        position = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not math.isfinite(position) or position < 0 or position <= self._last_position:
            position = max(self._index / self._native_fps, self._last_position + 1 / self._native_fps)
        self._last_position = position
        ts = self._opened_ts + position
        self._index += 1
        self._sample += 1
        return self._frame(np.asarray(image, dtype=np.uint8), ts)

    def audio_until(self, ts: float) -> list[tuple[FloatArray, float]]:
        """The video's sound up to frame time ``ts`` (nothing if it has no audio track)."""
        if self._audio is None and not self._audio_failed and self._path is not None:
            try:
                self._audio = FileAudio(self._path, self._opened_ts)
            except Exception:  # no track, or a format PyAV cannot read: video only
                log.info("file_audio_unavailable", source=self.source_id)
                self._audio_failed = True
        return self._audio.until(ts) if self._audio is not None else []

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        if self._audio is not None:
            self._audio.close()
            self._audio = None


class _LatestSource(_Source):
    def __init__(self, source_id: str, target_fps: float, settings: Settings) -> None:
        super().__init__(source_id, target_fps, settings)
        self._condition = Condition()
        self._closed = True
        self._latest: tuple[ImageArray, float] | None = None
        self._error: SourceError | None = None
        self._next_read = 0.0
        self._arrival = time.monotonic()
        self._last_ts = -math.inf

    def open(self) -> None:
        with self._condition:
            if self._closed:
                self._closed = False
                self._error = None
                self._next_read = 0.0
                self._last_ts = -math.inf
                self._arrival = time.monotonic()

    def _publish(self, image: ImageArray, ts: float) -> bool:
        with self._condition:
            if self._closed or ts < self._last_ts:
                return False
            if self._latest is not None:
                self.frames_dropped += 1
            self._last_ts = ts
            self._latest = image, ts
            self._arrival = time.monotonic()
            self._condition.notify_all()
            return True

    def read(self, timeout_s: float = 1.0) -> Frame | None:
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while not self._closed:
                if self._error:
                    raise self._error
                now = time.monotonic()
                if self._latest is not None and now >= self._next_read:
                    image, ts = self._latest
                    self._latest = None
                    next_tick = self._next_read + self.period
                    self._next_read = next_tick if next_tick > now else now + self.period
                    break
                remaining = deadline - now
                if remaining <= 0:
                    return None
                self._condition.wait(min(remaining, self._next_read - now) if self._latest else remaining)
            else:
                return None
        return self._frame(image, ts)

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._latest = None
            self._condition.notify_all()


class BrowserSource(_LatestSource):
    source_type = SourceType.BROWSER

    def __init__(self, source_id: str, target_fps: float, settings: Settings) -> None:
        super().__init__(source_id, target_fps, settings)
        self._audio = AudioChunks()

    def push_audio(self, pcm16: bytes, sample_rate: int, received_ts: float) -> bool:
        return self._audio.push_pcm16(pcm16, sample_rate, received_ts)

    def audio_until(self, ts: float) -> list[tuple[FloatArray, float]]:
        # Sound and frames are both stamped on arrival; whatever has arrived is current.
        return self._audio.take()

    def push_jpeg(self, data: bytes, received_ts: float) -> bool:
        if not data or not math.isfinite(received_ts):
            return False
        try:
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            return False
        return image is not None and self._publish(np.asarray(image, dtype=np.uint8), received_ts)

    @property
    def last_frame_age_s(self) -> float:
        with self._condition:
            return time.monotonic() - self._arrival


class _CaptureSource(_LatestSource):
    _thread: Thread | None = None

    def _connect(self) -> cv2.VideoCapture:
        if self.source_type == SourceType.RTSP:
            params = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                LIMITS.network_timeout_ms,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                LIMITS.network_timeout_ms,
            ]
            cap = cv2.VideoCapture(self.source_id, cv2.CAP_FFMPEG, params)
            if cap.isOpened():
                return cap
            cap.release()
        else:
            apis = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if sys.platform == "win32" else (cv2.CAP_ANY,)
            try:
                index = int(self.source_id)
            except ValueError:
                raise SourceError("Camera ID must be an integer") from None
            for api in apis:
                cap = cv2.VideoCapture(index, api)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    return cap
                cap.release()
        raise SourceError(f"Cannot open {self.source_type} source")

    def open(self) -> None:
        if self._thread is not None:
            return
        cap = self._connect()
        super().open()
        self._stop = Event()
        self._thread = Thread(
            target=self._reader, args=(cap,), daemon=True, name=f"capture-{self.source_type}"
        )
        self._thread.start()

    def _reader(self, cap: cv2.VideoCapture | None) -> None:
        failures = 0
        try:
            while not self._stop.is_set():
                if cap is not None:
                    try:
                        ok, image = cap.read()
                    except cv2.error:
                        ok = False
                    if ok:
                        failures = 0
                        self._publish(np.asarray(image, dtype=np.uint8), time.time())
                        continue
                    cap.release()
                    cap = None
                if failures >= self.settings.source_reconnect_max_attempts:
                    raise SourceError(f"{self.source_type} reconnect attempts exhausted")
                if self._stop.wait(min(LIMITS.initial_backoff * 2**failures, LIMITS.max_backoff)):
                    return
                failures += 1
                try:
                    cap = self._connect()
                except (cv2.error, SourceError):
                    continue
        except Exception as exc:
            with self._condition:
                self._error = SourceError(str(exc))
                self._condition.notify_all()
        finally:
            if cap is not None:
                cap.release()

    def close(self) -> None:
        super().close()
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None


class WebcamSource(_CaptureSource):
    source_type = SourceType.WEBCAM


class RtspSource(_CaptureSource):
    source_type = SourceType.RTSP


def open_source(
    source_type: SourceType | str, source_id: str, target_fps: float, settings: Settings
) -> FrameSource:
    factories: dict[SourceType, type[FileSource] | type[_LatestSource]] = {
        SourceType.FILE: FileSource,
        SourceType.BROWSER: BrowserSource,
        SourceType.WEBCAM: WebcamSource,
        SourceType.RTSP: RtspSource,
    }
    source = factories[SourceType(source_type)](source_id, target_fps, settings)
    source.open()
    return source
