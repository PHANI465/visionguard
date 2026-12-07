from dataclasses import replace

import numpy as np
import pytest

from backend.audio import SAMPLE_RATE
from backend.audio.analyzer import AudioThresholds, AudioWindow
from backend.audio.monitor import AudioMonitor, AudioSignalThresholds
from backend.core.testing import make_fused
from backend.core.types import FloatArray, FusedFeatures


class ScriptedAnalyzer:
    """Each window's content comes from a per-second script; quiet otherwise."""

    thresholds = AudioThresholds()

    def __init__(self, script: dict[int, str]) -> None:
        self.script = script
        self.ends: list[float] = []
        self.closed = False

    def analyze(self, samples: FloatArray, end_ts: float) -> AudioWindow:
        assert len(samples) == SAMPLE_RATE
        self.ends.append(end_ts)
        kind = self.script.get(round(end_ts), "quiet")
        return AudioWindow(
            end_ts=end_ts,
            level_db=-30.0 if kind != "quiet" else -70.0,
            speech=0.9 if kind == "speech" else 0.0,
            whisper=0.6 if kind == "whisper" else 0.0,
            ring=0.8 if kind == "ring" else 0.0,
            top=kind,
            noise="Vacuum cleaner" if kind == "noise" else None,
        )

    def close(self) -> None:
        self.closed = True


class FakeSource:
    """Delivers 0.25 s chunks of sound up to the frame time, from ``start`` on."""

    def __init__(self, start: float = 0.0, gaps: tuple[tuple[float, float], ...] = ()) -> None:
        self.at = start
        self.gaps = gaps

    def audio_until(self, ts: float) -> list[tuple[FloatArray, float]]:
        out = []
        while self.at + 0.25 <= ts + 1e-9:
            self.at += 0.25
            if any(a < self.at <= b for a, b in self.gaps):
                continue
            out.append((np.zeros(SAMPLE_RATE // 4, dtype=np.float32), self.at))
        return out


def frame(ts: float, mar: float | None = 0.1) -> FusedFeatures:
    fused = make_fused(timestamp=ts)
    fused.signals.face_present = mar is not None
    fused.signals.mar = mar
    return fused


def run(
    monitor: AudioMonitor, start: float, end: float, mar: float | None = 0.1, wobble: float = 0.0
) -> list[FusedFeatures]:
    out = []
    ts, i = start, 0
    while ts <= end + 1e-9:
        m = None if mar is None else mar + (wobble if i % 2 else -wobble)
        fused = frame(ts, m)
        monitor.update(fused)
        out.append(fused)
        ts, i = round(ts + 0.2, 3), i + 1
    return out


def test_windows_are_whole_seconds_on_the_sound_clock() -> None:
    analyzer = ScriptedAnalyzer({})
    monitor = AudioMonitor(FakeSource(start=100.0), analyzer)
    frames = run(monitor, 100.0, 104.0)
    assert analyzer.ends == [101.0, 102.0, 103.0, 104.0]
    assert not frames[0].signals.audio_active  # nothing heard yet
    last = frames[-1].signals
    assert last.audio_active
    assert last.sound_db == -70.0
    assert last.sound_label == "quiet"
    assert not last.speech
    assert not last.whispering
    assert not last.phone_ring
    assert not last.background_noise
    assert not last.second_voice


def test_a_gap_drops_the_partial_second() -> None:
    analyzer = ScriptedAnalyzer({})
    monitor = AudioMonitor(FakeSource(gaps=((1.4, 2.6),)), analyzer)
    run(monitor, 0.0, 5.0)
    # 1.25 s is left half-filled; the next whole second runs from the first chunk after the gap
    assert analyzer.ends == [1.0, 3.5, 4.5]


def test_speech_whisper_and_ring_hold_briefly() -> None:
    monitor = AudioMonitor(FakeSource(), ScriptedAnalyzer({2: "speech", 5: "whisper", 8: "ring"}))
    frames = {round(f.timestamp, 1): f.signals for f in run(monitor, 0.0, 12.0, wobble=0.1)}
    assert frames[2.0].speech
    assert frames[2.0].sound_label == "speech"
    assert frames[3.4].speech  # held speech_hold_s
    assert not frames[3.8].speech
    assert frames[5.0].whispering
    assert frames[5.0].sound_label == "whispering"
    assert frames[8.0].phone_ring
    assert frames[8.0].sound_label == "phone ringing"
    assert frames[10.8].phone_ring  # held ring_hold_s
    assert not frames[11.2].phone_ring


def test_sustained_noise_is_background_noise_but_a_bang_is_not() -> None:
    noisy = {s: "noise" for s in range(1, 12)}
    frames = run(AudioMonitor(FakeSource(), ScriptedAnalyzer(noisy)), 0.0, 11.0)
    flags = [f.signals.background_noise for f in frames]
    first = flags.index(True)
    assert 4.8 <= frames[first].timestamp <= 5.2  # noise_min_windows seconds of noise
    assert all(flags[first:])
    assert frames[-1].signals.sound_label == "vacuum cleaner"
    bang = run(AudioMonitor(FakeSource(), ScriptedAnalyzer({3: "noise"})), 0.0, 11.0)
    assert not any(f.signals.background_noise for f in bang)


def test_speech_over_a_still_mouth_is_a_second_voice() -> None:
    talk = {s: "speech" for s in range(1, 8)}
    still = run(AudioMonitor(FakeSource(), ScriptedAnalyzer(talk)), 0.0, 7.0, mar=0.1)
    assert still[-1].signals.second_voice
    moving = run(AudioMonitor(FakeSource(), ScriptedAnalyzer(talk)), 0.0, 7.0, mar=0.3, wobble=0.1)
    assert moving[-1].signals.speech
    assert not moving[-1].signals.second_voice  # the subject is talking
    unseen = run(AudioMonitor(FakeSource(), ScriptedAnalyzer(talk)), 0.0, 7.0, mar=None)
    assert unseen[-1].signals.speech
    assert not unseen[-1].signals.second_voice  # no face, no proof either way
    one_second = run(AudioMonitor(FakeSource(), ScriptedAnalyzer({3: "speech"})), 0.0, 4.0, mar=0.1)
    assert not any(f.signals.second_voice for f in one_second)


def test_sound_that_stops_goes_stale() -> None:
    source = FakeSource(gaps=((3.0, 99.0),))
    frames = run(AudioMonitor(source, ScriptedAnalyzer({})), 0.0, 8.0)
    by_ts = {round(f.timestamp, 1): f.signals.audio_active for f in frames}
    assert by_ts[3.0]
    assert by_ts[5.8]  # the last window ended at 3.0: within stale_s
    assert not by_ts[6.2]


def test_close_closes_the_analyzer() -> None:
    analyzer = ScriptedAnalyzer({})
    AudioMonitor(FakeSource(), analyzer, replace(AudioSignalThresholds())).close()
    assert analyzer.closed


@pytest.mark.parametrize("threshold", [AudioSignalThresholds().mouth_still_std])
def test_the_still_mouth_threshold_sits_below_talking(threshold: float) -> None:
    # The activity heuristic calls 0.08 MAR deviation talking; still must be well under it.
    from backend.activity.heuristic import HeuristicThresholds

    assert threshold < HeuristicThresholds().mar_std / 2
