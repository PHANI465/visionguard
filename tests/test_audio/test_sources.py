from pathlib import Path

import numpy as np
import pytest

from backend.audio import SAMPLE_RATE
from backend.audio.sources import LIMITS, AudioChunks, FileAudio, pcm16_to_float, resample
from backend.capture.sources import FileSource
from backend.config import Settings

ROOT = Path(__file__).resolve().parents[2]
TALKING = ROOT / "data" / "sample_videos" / "talking.mp4"


def dominant_hz(samples: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(samples))
    return float(np.fft.rfftfreq(len(samples), 1 / rate)[spectrum.argmax()])


@pytest.mark.parametrize("rate", [8_000, 16_000, 44_100, 48_000])
def test_resampling_keeps_length_and_pitch(rate: int) -> None:
    t = np.arange(rate) / rate
    out = resample((0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), rate)
    assert out.dtype == np.float32
    assert len(out) == pytest.approx(SAMPLE_RATE, abs=1)
    assert dominant_hz(out, SAMPLE_RATE) == pytest.approx(440, abs=2)


def test_pcm16_decoding_ignores_a_trailing_odd_byte() -> None:
    data = np.array([0, 16384, -32768], dtype="<i2").tobytes() + b"\x01"
    np.testing.assert_allclose(pcm16_to_float(data), [0.0, 0.5, -1.0])


def test_chunks_are_taken_once_and_capped() -> None:
    chunks = AudioChunks()
    assert not chunks.push_pcm16(b"\x00\x00", 1_000, 1.0)  # rate out of range
    assert not chunks.push_pcm16(b"", 16_000, 1.0)
    assert not chunks.push_pcm16(b"\x00\x00", 16_000, float("nan"))
    second = np.zeros(SAMPLE_RATE, dtype=np.float32)
    for i in range(int(LIMITS.max_queued_s) + 5):
        chunks.push(second, float(i))
    taken = chunks.take()
    assert len(taken) == int(LIMITS.max_queued_s)  # the oldest dropped
    assert taken[-1][1] == LIMITS.max_queued_s + 4
    assert chunks.take() == []


@pytest.mark.skipif(not TALKING.is_file(), reason="sample videos not present")
def test_file_audio_follows_the_frame_clock() -> None:
    pytest.importorskip("av")
    audio = FileAudio(TALKING, start_ts=1000.0)
    first = audio.until(1005.0)
    assert first
    assert 1005.0 <= first[-1][1] < 1005.5  # decodes just past the frame time
    rest = audio.until(1e9)
    ends = [end for _, end in first + rest]
    assert ends == sorted(ends)
    total = sum(len(samples) for samples, _ in first + rest) / SAMPLE_RATE
    assert total == pytest.approx(ends[-1] - 1000.0, abs=0.3)  # the AAC track starts a little late
    assert 39 < total < 42  # talking.mp4 is about 40 s
    assert audio.until(1e9) == []
    audio.close()


def test_a_video_without_sound_has_no_audio(tmp_path: Path) -> None:
    pytest.importorskip("av")
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "silent.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 36))
    for _ in range(10):
        writer.write(np.zeros((36, 64, 3), dtype=np.uint8))
    writer.release()
    with pytest.raises(ValueError, match="no audio track"):
        FileAudio(path, 0.0)
    source = FileSource(str(path), 5.0, Settings())
    source.open()
    try:
        assert source.audio_until(1e12) == []
        assert source.audio_until(1e12) == []  # and it does not retry
    finally:
        source.close()
