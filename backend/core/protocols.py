"""Interfaces between streams. OWNED BY THE LEAD.

Stream A implements FrameSource + Perceptor.
Stream B implements ActivityClassifier + AnomalyScorer and the pipeline runner,
which consumes FrameSource/Perceptor and emits to an EventSink.
Stream D (platform) implements EventSink + SnapshotStore and starts runners.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from backend.core.events import VGEvent
from backend.core.types import (
    ActivityPrediction,
    AnomalyResult,
    BBox,
    FloatArray,
    Frame,
    FusedFeatures,
    ImageArray,
    SourceType,
)


class SourceError(RuntimeError):
    """Raised by FrameSource when the source cannot be opened or is permanently lost."""


@runtime_checkable
class FrameSource(Protocol):
    source_type: SourceType
    source_id: str

    @property
    def is_live(self) -> bool:
        """True for webcam/RTSP/browser (real-time pacing), False for files (process every sampled frame)."""
        ...

    def open(self) -> None:
        """Open the device/stream. Raises SourceError on failure."""
        ...

    def read(self, timeout_s: float = 1.0) -> Frame | None:
        """Return the next sampled frame at the configured target FPS.

        Returns None if no frame arrived within ``timeout_s`` (live) or at end
        of stream (file; then ``exhausted`` is True). Live sources reconnect
        transparently with backoff and raise SourceError only after giving up.
        """
        ...

    @property
    def exhausted(self) -> bool: ...

    @property
    def frames_dropped(self) -> int:
        """Cumulative frames discarded since open (latest-frame overwrite, decode failures)."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class AudioSource(Protocol):
    """A source that also carries sound (W4 P4): the browser microphone, a video's audio track."""

    def audio_until(self, ts: float) -> list[tuple[FloatArray, float]]:
        """Mono float32 chunks at 16 kHz as (samples, epoch seconds of the last sample), in
        order, available up to ``ts`` (a frame timestamp). Each chunk is returned once."""
        ...


@runtime_checkable
class BrowserFrameSource(FrameSource, Protocol):
    """A FrameSource fed by /ws/ingest: the API layer pushes JPEG bytes into it."""

    def push_jpeg(self, data: bytes, received_ts: float) -> bool:
        """Decode and publish one frame. Returns False (and drops it) if undecodable."""
        ...

    def push_audio(self, pcm16: bytes, sample_rate: int, received_ts: float) -> bool:
        """Queue little-endian int16 mono samples that ended at ``received_ts``. False if invalid."""
        ...

    @property
    def last_frame_age_s(self) -> float:
        """Seconds since the last pushed frame, or since open() if none has arrived yet."""
        ...


@runtime_checkable
class Perceptor(Protocol):
    """Frame → FusedFeatures. Runs pose, face/gaze and object branches (in parallel)
    and fuses them. Must be safe to call from one worker thread; not re-entrant."""

    def process(self, frame: Frame) -> FusedFeatures: ...

    def close(self) -> None: ...


@runtime_checkable
class ActivityClassifier(Protocol):
    name: str
    window_size: int  # frames per window (default 30)
    stride: int  # classify every N frames (default 5)

    def predict(self, window: Sequence[FusedFeatures]) -> ActivityPrediction:
        """``window`` is the most recent ``window_size`` frames, oldest first
        (may be shorter at session start; implementations must handle len>=1)."""
        ...


@runtime_checkable
class AnomalyScorer(Protocol):
    def update(self, features: FusedFeatures, activity: ActivityPrediction | None) -> AnomalyResult:
        """Called once per frame, in order."""
        ...

    def reset(self) -> None: ...


@runtime_checkable
class EventSink(Protocol):
    def emit(self, event: VGEvent) -> None:
        """Thread-safe and non-blocking. May be called from the pipeline worker thread.
        Under backpressure the sink drops OverlayEvents first, never Anomaly/Activity/Session events."""
        ...


@runtime_checkable
class SnapshotStore(Protocol):
    def save(self, session_id: str, event_id: str, image: ImageArray, face_boxes: Sequence[BBox]) -> str:
        """Blur faces, encode JPEG, persist; return the stored path."""
        ...
