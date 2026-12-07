"""Per-session sound monitoring (W4 P4): one-second windows -> frame signals.

Called from the pipeline thread once per processed frame. It takes the sound that arrived up to
the frame, analyzes every complete second, and sets the audio fields of ``fused.signals``. All
durations use the sound's own timestamps (the frame clock).

Second voice: speech heard while the subject's mouth stays still. The mouth aspect ratio barely
moves for a closed or resting mouth and swings while talking (the activity heuristic uses a 0.08
standard deviation for talking), so speech over a still, visible mouth is someone else: a person
off camera, a call on speaker, a recording. A face that is not seen proves nothing either way.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from backend.audio import SAMPLE_RATE
from backend.audio.analyzer import AudioThresholds, AudioWindow
from backend.core.protocols import AudioSource
from backend.core.types import FloatArray, FusedFeatures


class WindowAnalyzer(Protocol):
    thresholds: AudioThresholds

    def analyze(self, samples: FloatArray, end_ts: float) -> AudioWindow: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class AudioSignalThresholds:
    speech_hold_s: float = 1.5  # a speech second counts this long after it ends
    ring_hold_s: float = 3.0
    noise_window_s: float = 10.0  # background noise: share of the last seconds that were noisy
    noise_share: float = 0.6
    noise_min_windows: int = 5
    second_voice_s: float = 2.0  # speech over a still mouth for this long
    mouth_still_std: float = 0.03  # MAR standard deviation of a mouth that is not talking
    min_mouth_samples: int = 4
    stale_s: float = 3.0  # no sound for this long: audio inactive
    gap_s: float = 0.5  # a jump this large between chunks starts a new window
    history_s: float = 15.0


class AudioMonitor:
    def __init__(
        self,
        source: AudioSource,
        analyzer: WindowAnalyzer,
        thresholds: AudioSignalThresholds = AudioSignalThresholds(),
    ) -> None:
        self.source = source
        self.analyzer = analyzer
        self.thresholds = thresholds
        self._pending: FloatArray = np.zeros(0, dtype=np.float32)
        self._pending_end: float | None = None
        self._windows: deque[AudioWindow] = deque()
        self._mouth: deque[tuple[float, float | None]] = deque()

    @property
    def latest(self) -> AudioWindow | None:
        return self._windows[-1] if self._windows else None

    def update(self, fused: FusedFeatures) -> None:
        ts = fused.timestamp
        for samples, end_ts in self.source.audio_until(ts):
            self._add(samples, end_ts)
        t = self.thresholds
        while self._windows and self._windows[0].end_ts < ts - t.history_s:
            self._windows.popleft()
        signals = fused.signals
        self._mouth.append((ts, signals.mar if signals.face_present else None))
        while self._mouth and self._mouth[0][0] < ts - t.second_voice_s:
            self._mouth.popleft()
        latest = self.latest
        if latest is None or ts - latest.end_ts > t.stale_s:
            return
        a = self.analyzer.thresholds
        recent = [w for w in self._windows if w.end_ts <= ts + 1.0]
        signals.audio_active = True
        signals.sound_db = round(latest.level_db, 1)
        signals.speech = any(w.speech >= a.speech and w.end_ts >= ts - t.speech_hold_s for w in recent)
        signals.whispering = any(w.whisper >= a.whisper and w.end_ts >= ts - t.speech_hold_s for w in recent)
        signals.phone_ring = any(w.ring >= a.ring and w.end_ts >= ts - t.ring_hold_s for w in recent)
        noisy = [w.noise is not None for w in recent if w.end_ts >= ts - t.noise_window_s]
        signals.background_noise = (
            len(noisy) >= t.noise_min_windows and sum(noisy) / len(noisy) >= t.noise_share
        )
        signals.second_voice = self._second_voice(ts, recent)
        signals.sound_label = self._label(latest)

    def _label(self, window: AudioWindow) -> str:
        a = self.analyzer.thresholds
        if window.speech >= a.speech:
            return "speech"
        if window.whisper >= a.whisper:
            return "whispering"
        if window.ring >= a.ring:
            return "phone ringing"
        if window.noise is not None:
            return window.noise.lower()
        return "quiet"

    def _second_voice(self, ts: float, recent: list[AudioWindow]) -> bool:
        t, a = self.thresholds, self.analyzer.thresholds
        span = [w for w in recent if w.end_ts >= ts - t.second_voice_s]
        if len(span) < 2 or not all(w.speech >= a.speech for w in span):
            return False
        mars = [m for _, m in self._mouth]
        seen = [m for m in mars if m is not None]
        if len(seen) < t.min_mouth_samples or len(seen) < 0.7 * len(mars):
            return False
        return float(np.std(seen)) < t.mouth_still_std

    def _add(self, samples: FloatArray, end_ts: float) -> None:
        t = self.thresholds
        start = end_ts - len(samples) / SAMPLE_RATE
        if self._pending_end is None or abs(start - self._pending_end) > t.gap_s:
            self._pending = np.zeros(0, dtype=np.float32)  # a gap: drop the partial second
        self._pending = np.concatenate([self._pending, samples])
        self._pending_end = end_ts
        while len(self._pending) >= SAMPLE_RATE:
            window_end = end_ts - (len(self._pending) - SAMPLE_RATE) / SAMPLE_RATE
            self._windows.append(self.analyzer.analyze(self._pending[:SAMPLE_RATE], window_end))
            self._pending = self._pending[SAMPLE_RATE:]

    def close(self) -> None:
        self.analyzer.close()
