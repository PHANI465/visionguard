"""YAMNet on the sample clips' own sound (needs models/yamnet.tflite and the sample videos)."""

from pathlib import Path

import numpy as np
import pytest

from backend.audio import SAMPLE_RATE
from backend.audio.analyzer import YamnetAnalyzer
from backend.audio.monitor import AudioMonitor
from backend.audio.sources import FileAudio
from backend.core.testing import make_fused
from tests.clips import require_clip

pytestmark = pytest.mark.models

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "yamnet.tflite"


@pytest.fixture(scope="module")
def analyzer() -> YamnetAnalyzer:
    if not MODEL.is_file():
        pytest.fail("models/yamnet.tflite missing: uv run python scripts/download_models.py --only audio")
    pytest.importorskip("av")
    return YamnetAnalyzer(MODEL)


class Track:
    def __init__(self, name: str) -> None:
        self.audio = FileAudio(require_clip(f"{name}.mp4"), 0.0)

    def audio_until(self, ts: float) -> list[tuple[np.ndarray, float]]:
        return self.audio.until(ts)


def heard(analyzer: YamnetAnalyzer, name: str, seconds: float) -> dict[float, dict[str, object]]:
    """Signals per frame at 5 fps over the clip; no face, so no second-voice claim."""
    monitor = AudioMonitor(Track(name), analyzer)
    out = {}
    for i in range(int(seconds * 5)):
        fused = make_fused(timestamp=i / 5)
        fused.signals.face_present = False
        monitor.update(fused)
        s = fused.signals
        out[i / 5] = {
            "active": s.audio_active,
            "speech": s.speech,
            "noise": s.background_noise,
            "second": s.second_voice,
            "label": s.sound_label,
        }
    return out


def test_talking_is_speech_and_the_quiet_clips_are_quiet(analyzer: YamnetAnalyzer) -> None:
    talking = heard(analyzer, "talking", 40)
    middle = [v for t, v in talking.items() if 3 <= t <= 34]
    assert sum(bool(v["speech"]) for v in middle) / len(middle) >= 0.8
    assert not any(v["second"] for v in talking.values())  # the face is unknown here
    for name, seconds in (("focused", 90), ("second_person", 55)):
        quiet = heard(analyzer, name, seconds)
        assert all(v["active"] for t, v in quiet.items() if t >= 2)
        assert not any(v["speech"] or v["noise"] for v in quiet.values())


def test_the_phone_call_is_heard(analyzer: YamnetAnalyzer) -> None:
    phone = heard(analyzer, "phone", 54)
    speech = sorted(t for t, v in phone.items() if v["speech"])
    assert speech
    assert speech[0] >= 41.5  # the labelled call is 41.5-48.5 s
    assert speech[-1] <= 51.0  # plus the speech hold


def test_noise_is_noise_and_silence_is_quiet(analyzer: YamnetAnalyzer) -> None:
    rng = np.random.default_rng(0)
    noise = analyzer.analyze((0.2 * rng.normal(size=SAMPLE_RATE)).astype(np.float32), 1.0)
    assert noise.noise is not None
    assert noise.speech < 0.5
    silence = analyzer.analyze(np.zeros(SAMPLE_RATE, dtype=np.float32), 1.0)
    assert silence.noise is None
    assert silence.top == "Silence"
    assert silence.level_db < -100
