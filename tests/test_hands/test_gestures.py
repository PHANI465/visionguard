import numpy as np
import pytest

from backend.core.types import HandGesture
from backend.hands.gestures import _bend, classify, fingers
from tests.test_hands.shapes import Thumb, hand_world


@pytest.mark.parametrize(
    ("straight", "thumb", "gesture"),
    [
        (("index", "middle", "ring", "pinky"), "out", HandGesture.OPEN_PALM),
        (("index", "middle", "ring", "pinky"), "tucked", HandGesture.OPEN_PALM),
        ((), "tucked", HandGesture.FIST),
        ((), "out", HandGesture.THUMB),
        (("index",), "tucked", HandGesture.POINT),
        (("index", "middle"), "tucked", HandGesture.PEACE),
        (("middle",), "tucked", HandGesture.MIDDLE_FINGER),
        (("middle", "ring", "pinky"), "pinch", HandGesture.PINCH),  # OK sign
        (("ring", "pinky"), "tucked", HandGesture.OTHER),
    ],
)
def test_static_gestures(straight: tuple[str, ...], thumb: Thumb, gesture: HandGesture) -> None:
    assert classify(fingers(hand_world(straight, thumb))) == gesture


def test_a_half_bent_hand_is_neither_straight_nor_curled() -> None:
    shape = fingers(hand_world((), "tucked", half=("index", "middle", "ring", "pinky")))
    assert shape.extended == 0
    assert not any(shape.curled)
    assert classify(shape) == HandGesture.OTHER


def test_middle_finger_needs_the_neighbours_curled() -> None:
    # Middle straight but index only half bent: not clearly the rude gesture.
    shape = fingers(hand_world(("middle",), "tucked", half=("index",)))
    assert classify(shape) == HandGesture.OTHER


def test_counts_and_pinch() -> None:
    open_hand = fingers(hand_world(thumb="out"))
    assert (open_hand.extended, open_hand.thumb_out, open_hand.pinched) == (4, True, False)
    pen = fingers(hand_world((), "pinch"))
    assert pen.pinched
    assert classify(pen) == HandGesture.PINCH


def test_bend_ignores_size_and_rotation() -> None:
    world = hand_world(("index",), "tucked")
    turn = np.radians(37)
    rotation = np.array(
        [[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]], dtype=np.float32
    )
    moved = (world @ rotation.T) * 2.5
    assert classify(fingers(moved)) == classify(fingers(world)) == HandGesture.POINT
    assert _bend(world, (5, 6, 7, 8)) == pytest.approx(0.0, abs=1e-3)
    assert _bend(world, (9, 10, 11, 12)) == pytest.approx(160.0, abs=1e-3)


def test_degenerate_points_do_not_crash() -> None:
    world = np.zeros((21, 3), dtype=np.float32)
    shape = fingers(world)
    assert not shape.pinched
    assert not shape.thumb_out
