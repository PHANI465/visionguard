from uuid import uuid4

import numpy as np

from backend.core.types import (
    BBox,
    FusedFeatures,
    GazeResult,
    HandGesture,
    ObjectClass,
    ObjectDetection,
    ObjectsResult,
    PersonPose,
    PoseResult,
    SeverityLevel,
    Signals,
)
from backend.core.types import PoseLandmark as L
from backend.objects.region import RegionObjects
from backend.perception.hands import (
    HandSignals,
    assign_hands,
    raised_open_hands,
    real_hands,
    veto_phones,
)
from backend.perception.overlay import to_overlay_event
from tests.test_hands.shapes import hand_world, make_hand

ASPECT = 16 / 9
OPEN = hand_world(thumb="out")
FIST = hand_world((), "tucked")
GRIP = hand_world((), "out", half=("index", "middle", "ring", "pinky"))


def pose(points: dict[L, tuple[float, float]]) -> PersonPose:
    keypoints = np.zeros((33, 4), dtype=np.float32)
    for index, (x, y) in points.items():
        keypoints[index] = (x, y, 0.0, 1.0)
    return PersonPose(keypoints, None, 0.9)


SEATED = {
    L.LEFT_SHOULDER: (0.62, 0.75),
    L.RIGHT_SHOULDER: (0.38, 0.75),
    L.LEFT_EAR: (0.56, 0.42),
    L.RIGHT_EAR: (0.44, 0.42),
}
FACE = BBox(0.43, 0.30, 0.57, 0.55)


def fused(pitch: float | None = 0.0, face: BBox | None = FACE, ts: float = 0.0) -> FusedFeatures:
    gaze = GazeResult(0, face is not None, int(face is not None), face, pitch_deg=pitch)
    return FusedFeatures(
        0,
        ts,
        "test",
        np.zeros(114, np.float32),
        Signals(head_pitch_deg=pitch),
        PoseResult(0, [], None),
        gaze,
        ObjectsResult(0, [], [], 1),
        (1280, 720),
    )


def test_hands_outside_the_primary_box_are_not_theirs() -> None:
    subject = BBox(0.0, 0.4, 0.3, 1.0)
    # The pose put a wrist on the other person's hand (talking.mp4): the box still rules it out.
    wrong = pose({**SEATED, L.LEFT_WRIST: (0.45, 0.9)})
    mine = make_hand(FIST, center=(0.15, 0.8))
    theirs = make_hand(FIST, center=(0.45, 0.9))
    assign_hands([mine, theirs], wrong, subject, ASPECT)
    assert (mine.primary, theirs.primary) == (True, False)


def test_with_both_wrists_placed_the_nearest_wrist_decides() -> None:
    subject = BBox(0.2, 0.2, 0.8, 1.0)
    both = pose({**SEATED, L.LEFT_WRIST: (0.65, 0.9), L.RIGHT_WRIST: (0.35, 0.9)})
    mine = make_hand(FIST, center=(0.36, 0.9))
    reaching_in = make_hand(FIST, center=(0.5, 0.3))
    assign_hands([mine, reaching_in], both, subject, ASPECT)
    assert (mine.primary, reaching_in.primary) == (True, False)


def test_without_a_box_or_pose_every_hand_is_the_subjects() -> None:
    hands = [make_hand(FIST, center=(0.1, 0.5)), make_hand(OPEN, center=(0.9, 0.5))]
    assign_hands(hands, None, None, ASPECT)
    assert all(hand.primary for hand in hands)


def test_a_hand_inside_a_face_is_the_face() -> None:
    phantom = make_hand(FIST, center=(0.5, 0.45), scale=0.6)
    beside = make_hand(GRIP, center=(0.62, 0.42))
    assert real_hands([phantom, beside], [FACE]) == [beside]


def test_an_open_hand_is_not_a_phone_unless_the_detector_is_sure() -> None:
    hand = make_hand(OPEN, center=(0.5, 0.3))
    inside = BBox(hand.bbox.x1 + 0.01, hand.bbox.y1 + 0.01, hand.bbox.x2 - 0.01, hand.bbox.y2 - 0.01)
    weak = ObjectDetection(ObjectClass.PHONE, "cell phone", 0.5, inside)
    sure = ObjectDetection(ObjectClass.PHONE, "cell phone", 0.9, inside)
    book = ObjectDetection(ObjectClass.BOOK, "book", 0.5, inside)
    elsewhere = ObjectDetection(ObjectClass.PHONE, "cell phone", 0.5, BBox(0.8, 0.8, 0.9, 0.95))
    objects = RegionObjects(0, [weak, sure, book, elsewhere], [], 1, {ObjectClass.PHONE: 0.6})
    kept = veto_phones(objects, [hand])
    assert kept.detections == [sure, book, elsewhere]
    assert isinstance(kept, RegionObjects)
    assert kept.visible_scores == {ObjectClass.PHONE: 0.6}
    gripping = make_hand(GRIP, center=(0.5, 0.3))
    assert veto_phones(objects, [gripping]) is objects


def test_raised_open_hands() -> None:
    body = pose(SEATED)
    up = make_hand(OPEN, center=(0.3, 0.4), primary=True)
    down = make_hand(OPEN, center=(0.3, 0.95), primary=True)
    holding = make_hand(GRIP, center=(0.7, 0.9), primary=True)
    assert raised_open_hands([up], body)
    assert not raised_open_hands([down], body)
    assert not raised_open_hands([up, holding], body)  # the other hand may hold the phone
    assert not raised_open_hands([up], None)
    assert not raised_open_hands([make_hand(OPEN, center=(0.3, 0.4))], body)  # not the subject's


def test_gesture_signals_pick_the_most_telling_hand() -> None:
    signals = HandSignals()
    frame = fused()
    rude = make_hand(hand_world(("middle",)), center=(0.3, 0.6), primary=True)
    open_hand = make_hand(OPEN, center=(0.7, 0.6), primary=True)
    other = make_hand(OPEN, center=(0.9, 0.2))
    signals.update(frame, [rude, open_hand, other], pose(SEATED))
    s = frame.signals
    assert (s.hands_visible, s.hand_gesture, s.rude_gesture) == (2, HandGesture.MIDDLE_FINGER.value, True)
    assert s.hand_activity == "still"
    assert frame.hands == [rude, open_hand, other]
    none = fused()
    signals.update(none, [], pose(SEATED))
    assert (none.signals.hands_visible, none.signals.hand_gesture, none.signals.hand_activity) == (
        0,
        "none",
        "none",
    )


def test_hands_hidden_only_counts_after_the_hands_were_seen() -> None:
    signals = HandSignals()
    down = fused(pitch=-30.0)
    signals.update(down, [], pose(SEATED))
    assert not down.signals.hands_hidden_down  # never seen: the framing may not show them
    signals.update(fused(ts=1.0), [make_hand(FIST, center=(0.4, 0.9), primary=True)], pose(SEATED))
    later = fused(pitch=-30.0, ts=2.0)
    signals.update(later, [], pose(SEATED))
    assert later.signals.hands_hidden_down
    level = fused(pitch=-5.0, ts=3.0)
    signals.update(level, [], pose(SEATED))
    assert not level.signals.hands_hidden_down
    wrists = fused(pitch=-30.0, ts=4.0)
    signals.update(wrists, [], pose({**SEATED, L.LEFT_WRIST: (0.6, 0.9)}))
    assert not wrists.signals.hands_hidden_down  # the pose still sees a hand


def test_ear_grip_needs_a_curled_hand_reaching_the_ear() -> None:
    body = pose(SEATED)
    call = make_hand(GRIP, center=(0.62, 0.45), primary=True)
    assert call.bbox.y1 <= 0.42
    chin_rest = make_hand(FIST, center=(0.56, 0.56), scale=0.8, primary=True)
    wave = make_hand(OPEN, center=(0.62, 0.45), primary=True)
    for hands, expected in (([call], True), ([chin_rest], False), ([wave], False)):
        frame = fused()
        HandSignals().update(frame, hands, body)
        assert frame.signals.ear_grip is expected


def test_ear_grip_falls_back_to_the_face_and_shoulders() -> None:
    call = make_hand(GRIP, center=(0.62, 0.45), primary=True)
    no_ears = fused()
    shoulders = pose({L.LEFT_SHOULDER: (0.62, 0.75), L.RIGHT_SHOULDER: (0.38, 0.75)})
    HandSignals().update(no_ears, [call], shoulders)
    assert no_ears.signals.ear_grip  # the face box sides stand in for the ears
    no_face = fused(face=None)
    HandSignals().update(no_face, [call], pose(SEATED))
    assert no_face.signals.ear_grip  # face height from the shoulder width
    nothing = fused(face=None)
    HandSignals().update(nothing, [call], None)
    assert not nothing.signals.ear_grip


def test_overlay_carries_the_hands() -> None:
    frame = fused()
    HandSignals().update(frame, [make_hand(OPEN, primary=True)], None)
    event = to_overlay_event(uuid4(), frame, 0.0, SeverityLevel.NONE)
    assert len(event.hands) == 1
    hand = event.hands[0]
    assert (len(hand.landmarks), hand.gesture, hand.primary, hand.side) == (21, "open_palm", True, "right")
