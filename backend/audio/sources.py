"""Sound for the audio branch: browser microphone chunks and a video file's audio track.

Both produce mono float32 at 16 kHz as (samples, epoch seconds of the last sample), on the same
clock as the frames: browser chunks are stamped on arrival like browser frames, and file audio
is placed at the source's open time plus its position in the file, like file frames.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from backend.audio import SAMPLE_RATE
from backend.core.types import FloatArray


@dataclass(frozen=True)
class AudioLimits:
    max_queued_s: float = 30.0  # a stalled pipeline drops the oldest sound past this
    min_rate: int = 8_000
    max_rate: int = 96_000


LIMITS = AudioLimits()


def resample(samples: FloatArray, rate: int) -> FloatArray:
    """Linear resampling to 16 kHz. A box filter first keeps downsampling from aliasing much."""
    if rate == SAMPLE_RATE or not len(samples):
        return np.asarray(samples, dtype=np.float32)
    x = np.asarray(samples, dtype=np.float64)
    ratio = rate / SAMPLE_RATE
    if ratio >= 2:
        width = int(ratio)
        x = np.convolve(x, np.full(width, 1 / width), mode="same")
    n = max(1, round(len(x) / ratio))
    positions = np.arange(n) * ratio
    return np.asarray(np.interp(positions, np.arange(len(x)), x), dtype=np.float32)


def pcm16_to_float(data: bytes) -> FloatArray:
    usable = len(data) - len(data) % 2
    return np.frombuffer(data[:usable], dtype="<i2").astype(np.float32) / 32768.0


class AudioChunks:
    """Thread-safe queue of 16 kHz chunks: the API thread pushes, the pipeline thread takes."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._chunks: deque[tuple[FloatArray, float]] = deque()
        self._queued = 0

    def push(self, samples: FloatArray, end_ts: float) -> None:
        with self._lock:
            self._chunks.append((samples, end_ts))
            self._queued += len(samples)
            while self._queued > LIMITS.max_queued_s * SAMPLE_RATE and len(self._chunks) > 1:
                self._queued -= len(self._chunks.popleft()[0])

    def take(self) -> list[tuple[FloatArray, float]]:
        with self._lock:
            chunks, self._chunks, self._queued = list(self._chunks), deque(), 0
        return chunks

    def push_pcm16(self, data: bytes, sample_rate: int, received_ts: float) -> bool:
        if (
            not data
            or not (LIMITS.min_rate <= sample_rate <= LIMITS.max_rate)
            or not np.isfinite(received_ts)
        ):
            return False
        self.push(resample(pcm16_to_float(data), sample_rate), received_ts)
        return True


class FileAudio:
    """Decodes a video's audio track on demand, up to the frame being processed."""

    def __init__(self, path: Path, start_ts: float) -> None:
        import av  # PyAV (ml extra); imported here so sources without audio do not need it

        self._container = av.open(str(path))
        if not self._container.streams.audio:
            self._container.close()
            raise ValueError(f"{path.name} has no audio track")
        stream = self._container.streams.audio[0]
        self._time_base = float(stream.time_base) if stream.time_base else 1.0
        self._frames = self._container.decode(stream)
        self._resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        self._start = start_ts
        self._decoded_to = 0.0  # seconds into the file
        self._done = False

    def until(self, ts: float) -> list[tuple[FloatArray, float]]:
        out: list[tuple[FloatArray, float]] = []
        while not self._done and self._start + self._decoded_to < ts:
            frame = next(self._frames, None)
            if frame is None:
                self._done = True
                break
            begin = float(frame.pts) * self._time_base if frame.pts is not None else self._decoded_to
            for piece in self._resampler.resample(frame):
                samples = np.asarray(piece.to_ndarray(), dtype=np.float32).ravel()
                end = begin + len(samples) / SAMPLE_RATE
                out.append((samples, self._start + end))
                begin = self._decoded_to = end
        return out

    def close(self) -> None:
        self._container.close()
