"""Sound classes for one-second windows of microphone audio (W4 P4).

YAMNet (AudioSet's 521 classes) through the MediaPipe audio classifier, on CPU: about 5 ms per
second of audio. Each window gives its loudness (RMS, dBFS) and whether it holds speech,
whispering, a phone ringing, or another sound that counts as background noise.

Exams and serious profiles require a quiet room (W4 decision 6), so the noise test is broad:
any confident sound class that is not silence, speech, or the ordinary sounds of someone
working at a desk (typing, writing, a mouse, breathing).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import audio
from mediapipe.tasks.python.components.containers import audio_data

from backend.audio import SAMPLE_RATE
from backend.core.types import FloatArray

SPEECH = frozenset(
    {
        "Speech",
        "Male speech, man speaking",
        "Female speech, woman speaking",
        "Child speech, kid speaking",
        "Conversation",
        "Narration, monologue",
        "Babbling",
        "Speech synthesizer",
    }
)
WHISPER = frozenset({"Whispering"})
RING = frozenset(
    {"Telephone bell ringing", "Ringtone", "Telephone", "Telephone dialing, DTMF", "Dial tone", "Busy signal"}
)
# Not noise: silence, room tone and the sounds of working at a desk.
QUIET = frozenset(
    {
        "Silence",
        "Inside, small room",
        "Inside, large room or hall",
        "Typing",
        "Computer keyboard",
        "Typewriter",
        "Writing",
        "Mouse click",
        "Clicking",
        "Tick",
        "Tick-tock",
        "Breathing",
        "Sniff",
        "Rustle",
        "Paper rustling",
    }
)


@dataclass(frozen=True)
class AudioThresholds:
    speech: float = 0.5
    whisper: float = 0.25
    ring: float = 0.3
    noise: float = 0.3  # a non-quiet class at least this likely is background noise
    # Below this level a window is quiet whatever the classes say (dBFS of the RMS). With the
    # browser's noise suppression off, a silent room sits around -60 dBFS.
    quiet_db: float = -50.0
    max_results: int = 10


@dataclass(frozen=True)
class AudioWindow:
    end_ts: float  # epoch seconds of the window's last sample
    level_db: float
    speech: float  # best speech-class score
    whisper: float
    ring: float
    top: str  # the most likely class
    noise: str | None  # the background-noise class, if any


def level_db(samples: FloatArray) -> float:
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if len(samples) else 0.0
    return 20 * math.log10(max(rms, 1e-6))


class YamnetAnalyzer:
    """One second of float32 mono audio at 16 kHz -> AudioWindow."""

    def __init__(self, model: Path, thresholds: AudioThresholds = AudioThresholds()) -> None:
        self.thresholds = thresholds
        options = audio.AudioClassifierOptions(
            base_options=python.BaseOptions(model_asset_path=str(model)),
            max_results=thresholds.max_results,
            running_mode=audio.RunningMode.AUDIO_CLIPS,
        )
        self._classifier = audio.AudioClassifier.create_from_options(options)

    def analyze(self, samples: FloatArray, end_ts: float) -> AudioWindow:
        t = self.thresholds
        level = level_db(samples)
        data = audio_data.AudioData.create_from_array(np.asarray(samples, dtype=np.float32), SAMPLE_RATE)
        results = self._classifier.classify(data)
        scores: dict[str, float] = {}
        for result in results:  # one result per 0.975 s YAMNet frame: keep each class's best
            for category in result.classifications[0].categories:
                name = category.category_name or ""
                scores[name] = max(scores.get(name, 0.0), float(category.score or 0.0))
        top = max(scores, key=scores.__getitem__) if scores else "Silence"
        noise = None
        if level > t.quiet_db:
            loud = [
                (score, name)
                for name, score in scores.items()
                if score >= t.noise and name not in QUIET | SPEECH | WHISPER
            ]
            noise = max(loud)[1] if loud else None
        return AudioWindow(
            end_ts=end_ts,
            level_db=level,
            speech=max((scores.get(n, 0.0) for n in SPEECH), default=0.0),
            whisper=max((scores.get(n, 0.0) for n in WHISPER), default=0.0),
            ring=max((scores.get(n, 0.0) for n in RING), default=0.0),
            top=top,
            noise=noise,
        )

    def close(self) -> None:
        self._classifier.close()
