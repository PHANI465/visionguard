import numpy as np

from backend.core.types import FloatArray, HandActivity, HandObservation
from backend.hands.motion import HandMotion, HandMotionThresholds
from tests.test_hands.shapes import hand_world, make_hand

FPS = 5
ASPECT = 16 / 9


def run(motion: HandMotion, frames: list[list[HandObservation]], start: float = 0.0) -> list[HandActivity]:
    return [motion.update(start + i / FPS, hands, ASPECT) for i, hands in enumerate(frames)]


def with_thumb(world: FloatArray, offset: float) -> FloatArray:
    moved = world.copy()
    moved[3:5, 1] += offset  # the thumb tip and IP joint slide along the phone screen
    return moved


def test_no_hands_is_none() -> None:
    assert HandMotion().update(0.0, [], ASPECT) == HandActivity.NONE


def test_a_still_hand_is_still() -> None:
    hand = make_hand(hand_world((), "tucked"))
    assert run(HandMotion(), [[hand]] * 10)[-1] == HandActivity.STILL


def test_thumb_scrolling_with_the_hand_held_still() -> None:
    grip = hand_world((), "out", half=("index", "middle", "ring", "pinky"))
    swipes = [with_thumb(grip, 0.02 * (i % 2)) for i in range(10)]  # 2 cm flicks at 5 fps
    activity = run(HandMotion(), [[make_hand(w)] for w in swipes])
    assert activity[2] == HandActivity.STILL  # too little history yet
    assert activity[-1] == HandActivity.SCROLLING


def test_moving_the_whole_hand_is_not_scrolling() -> None:
    grip = hand_world((), "out", half=("index", "middle", "ring", "pinky"))
    frames = [[make_hand(with_thumb(grip, 0.02 * (i % 2)), center=(0.2 + 0.06 * i, 0.6))] for i in range(10)]
    assert run(HandMotion(), frames)[-1] == HandActivity.MOVING


def test_writing_is_a_moving_pen_grip() -> None:
    pen = hand_world((), "pinch")
    frames = [[make_hand(pen, center=(0.40 + 0.01 * (i % 3), 0.7 + 0.004 * i))] for i in range(10)]
    assert run(HandMotion(), frames)[-1] == HandActivity.WRITING


def test_scrolling_wins_over_a_still_second_hand() -> None:
    grip = hand_world((), "out", half=("index", "middle", "ring", "pinky"))
    resting = make_hand(hand_world((), "tucked"), center=(0.8, 0.7), side="left")
    frames = [[make_hand(with_thumb(grip, 0.02 * (i % 2)), center=(0.3, 0.6)), resting] for i in range(10)]
    assert run(HandMotion(), frames)[-1] == HandActivity.SCROLLING


def test_a_gap_starts_a_fresh_history() -> None:
    grip = hand_world((), "out", half=("index", "middle", "ring", "pinky"))
    motion = HandMotion()
    run(motion, [[make_hand(with_thumb(grip, 0.02 * (i % 2)))] for i in range(10)])
    # One second later (gap > max_gap_s): one sample is not enough to call it scrolling.
    assert motion.update(3.0, [make_hand(grip)], ASPECT) == HandActivity.STILL


def test_a_far_jump_is_another_hand() -> None:
    t = HandMotionThresholds()
    motion = HandMotion(t)
    hand = make_hand(hand_world((), "tucked"), center=(0.2, 0.6))
    motion.update(0.0, [hand], ASPECT)
    far = make_hand(hand_world((), "tucked"), center=(0.9, 0.6))
    # Matched to the first track this would be a fast move; as a new hand it has no history.
    assert motion.update(0.2, [far], ASPECT) == HandActivity.STILL


def test_degenerate_landmarks_are_skipped() -> None:
    hand = make_hand(hand_world())
    hand.world = np.zeros((21, 3), dtype=np.float32)
    assert HandMotion().update(0.0, [hand], ASPECT) == HandActivity.NONE
