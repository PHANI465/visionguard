from backend.core.testing import make_fused
from backend.core.types import FusedFeatures
from backend.perception.glances import GlanceCounter, GlanceThresholds

FPS = 5


def frame(i: int, pitch: float | None, *, writing: bool = False) -> FusedFeatures:
    # A below-shoulder right wrist; when writing it moves 0.1 shoulder widths per second.
    slots = {"pose_16_y": 0.5, "pose_12_y": 0.0, "pose_16_x": 0.02 * i if writing else 0.0}
    return make_fused(i, i / FPS, head_pitch_deg=pitch, pose_present=True, slots=slots)


def play(counter: GlanceCounter, start: int, pitches: list[float | None], **kwargs: bool) -> list[int]:
    return [counter.update(frame(start + i, p, **kwargs)) for i, p in enumerate(pitches)]


DOWN, UP = -30.0, 0.0


def test_a_glance_counts_once_after_two_seconds() -> None:
    counter = GlanceCounter()
    counts = play(counter, 0, [UP] * 3 + [DOWN] * 15 + [UP] * 3)
    # The look starts at frame 3 (0.6 s) and counts at 2.6 s (frame 13), once.
    assert counts.index(1) == 13
    assert counts[-1] == 1
    assert play(counter, 21, [DOWN] * 9 + [UP]) == [1] * 10  # 1.6 s look: too short


def test_writing_motion_and_still_hands() -> None:
    writing = GlanceCounter()
    assert play(writing, 0, [DOWN] * 20, writing=True)[-1] == 0
    still = GlanceCounter()
    assert play(still, 0, [DOWN] * 20)[-1] == 1


def test_face_dropouts_bridge_and_the_window_expires() -> None:
    counter = GlanceCounter(GlanceThresholds(window_s=10))
    # Face lost for 0.4 s mid-look: still one glance of 2.4 s.
    counts = play(counter, 0, [DOWN] * 5 + [None, None] + [DOWN] * 6 + [UP])
    assert counts[-1] == 1
    # A long dropout ends the look: two 1.2 s halves never count.
    other = GlanceCounter()
    assert play(other, 0, [DOWN] * 6 + [None] * 5 + [DOWN] * 6 + [UP])[-1] == 0
    # Glances count at 2, 10, 16 and 22 s. At 22 s the 10 s window holds the last two.
    for start in (40, 70, 100):
        counts = play(counter, start, [DOWN] * 12 + [UP])
    assert counts[-1] == 2
    assert play(counter, 200, [UP])[-1] == 0
