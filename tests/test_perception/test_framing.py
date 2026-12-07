import cv2
import numpy as np
import pytest

from backend.core.types import (
    BBox,
    Frame,
    FusedFeatures,
    GazeResult,
    ObjectClass,
    ObjectDetection,
    ObjectsResult,
    PersonPose,
    PoseFeatures,
    PoseResult,
    Posture,
    Signals,
)
from backend.core.types import PoseLandmark as L
from backend.perception.framing import (
    FramingCheck,
    FramingGate,
    FramingPhase,
    FramingThresholds,
    _mask,
    _thumbnail,
    assess,
    compare,
    framing_status,
)

W, H = 640, 360
RNG = np.random.default_rng(7)
# A textured room: smooth blobs, so a shift is visible to phase correlation and NCC.
ROOM = cv2.GaussianBlur(RNG.integers(0, 255, (H * 2, W * 2, 3), dtype=np.uint8), (0, 0), 6)
FEATURES = PoseFeatures(0, 0, 0, 1, 1, 0, 0, Posture.UPRIGHT, False, False, False)
FACE = BBox(0.42, 0.25, 0.58, 0.55)
PERSON = BBox(0.3, 0.2, 0.7, 1.0)


def view(dx: int = 0, dy: int = 0, brightness: float = 1.0) -> np.ndarray:
    x, y = W // 2 + dx, H // 2 + dy
    crop = ROOM[y : y + H, x : x + W].astype(np.float32) * brightness
    return np.clip(crop, 0, 255).astype(np.uint8)


def body(shoulders: bool = True, wrists: bool = False) -> PersonPose:
    keypoints = np.zeros((33, 4), dtype=np.float32)
    if shoulders:
        keypoints[L.LEFT_SHOULDER] = (0.62, 0.8, 0, 1)
        keypoints[L.RIGHT_SHOULDER] = (0.38, 0.8, 0, 1)
    if wrists:
        keypoints[L.LEFT_WRIST] = (0.65, 0.9, 0, 1)
    return PersonPose(keypoints, BBox(0.3, 0.2, 0.7, 1.0), 0.9)


def fused(
    ts: float,
    face: BBox | None = FACE,
    pose: PersonPose | None = None,
    hands: int = 0,
    person: BBox | None = PERSON,
) -> FusedFeatures:
    pose = pose if pose is not None else body()
    persons = [ObjectDetection(ObjectClass.PERSON, "person", 0.9, person)] if person else []
    return FusedFeatures(
        int(ts * 5),
        ts,
        "test",
        np.zeros(114, np.float32),
        Signals(hands_visible=hands),
        PoseResult(0, [pose], FEATURES),
        GazeResult(0, face is not None, int(face is not None), face),
        ObjectsResult(0, [], persons, len(persons)),
        (W, H),
    )


def frame(ts: float, image: np.ndarray) -> Frame:
    return Frame(image, ts, "test", int(ts * 5))


@pytest.mark.parametrize(
    ("face", "expected"),
    [
        (None, "can't see your face"),
        (BBox(0.47, 0.35, 0.53, 0.38), "Move closer"),
        (BBox(0.2, 0.0, 0.8, 0.9), "Move back"),
        (BBox(0.02, 0.3, 0.16, 0.55), "left edge of the picture: turn the camera a little to your right"),
        (BBox(0.84, 0.3, 0.98, 0.55), "right edge of the picture: turn the camera a little to your left"),
        (BBox(0.42, 0.0, 0.58, 0.2), "tilt the camera up"),
        (BBox(0.42, 0.65, 0.58, 0.95), "tilt the camera down"),
    ],
)
def test_guidance(face: BBox | None, expected: str) -> None:
    framing = assess(fused(0, face=face), hands_seen=True)
    assert framing.blocking
    assert expected in framing.blocking[0]


def test_shoulders_and_hands() -> None:
    assert assess(fused(0), hands_seen=True).blocking == ()
    no_shoulders = assess(fused(0, pose=body(shoulders=False)), hands_seen=True)
    assert "shoulders" in no_shoulders.blocking[0]
    no_hands = assess(fused(0), hands_seen=False)
    assert no_hands.blocking == ()  # advisory only: many laptop cameras cannot show the hands
    assert "tilt the camera down so your hands and desk show" in no_hands.advisory[0]
    low_face = assess(fused(0, face=BBox(0.42, 0.4, 0.58, 0.7)), hands_seen=False)
    assert "move the camera back" in low_face.advisory[0]
    assert no_shoulders.failed == {FramingCheck.SHOULDERS}
    assert no_hands.failed == {FramingCheck.HANDS}
    no_face = assess(fused(0, face=None), hands_seen=True)
    assert no_face.failed == {FramingCheck.FACE, FramingCheck.POSITION, FramingCheck.DISTANCE}
    assert not no_face.face_seen
    close_and_left = assess(fused(0, face=BBox(0.0, 0.1, 0.4, 0.9)), hands_seen=True)
    assert close_and_left.failed == {FramingCheck.DISTANCE, FramingCheck.POSITION}
    assert close_and_left.guidance == ("Move back from the camera a little.",)  # one step at a time


def test_compare_sees_shifts_and_ignores_light() -> None:
    reference = _thumbnail(view(), 160)
    everywhere = np.ones(reference.shape, dtype=np.bool_)
    assert compare(reference, _thumbnail(view(brightness=0.6), 160), everywhere)[1] > 0.95
    shift, similarity = compare(reference, _thumbnail(view(dx=64), 160), everywhere)
    assert shift == pytest.approx(0.1, abs=0.02)
    assert similarity < 0.9
    covered = _mask(reference.shape, [BBox(0.0, 0.0, 0.95, 1.0)])
    assert compare(reference, _thumbnail(view(dx=64), 160), covered) == (0.0, 1.0)


def run(
    gate: FramingGate,
    start: float,
    end: float,
    image: np.ndarray,
    *,
    face: BBox | None = FACE,
    hands: int = 0,
) -> list[FramingPhase]:
    phases = []
    ts = start
    while ts < end - 1e-9:
        phases.append(gate.update(frame(ts, image), fused(ts, face=face, hands=hands)).phase)
        ts = round(ts + 0.2, 3)
    return phases


def test_start_check_then_a_camera_move_pauses_until_it_is_back() -> None:
    gate = FramingGate()
    phases = run(gate, 0.0, 3.0, view(), face=None)
    assert set(phases) == {FramingPhase.CHECKING}  # no face: still checking
    phases = run(gate, 3.0, 6.0, view(), hands=1)
    assert phases[-1] == FramingPhase.OK  # framed for hold_s
    assert run(gate, 6.0, 10.0, view(dx=3), hands=1)[-1] == FramingPhase.OK  # a nudge is fine
    moved = run(gate, 10.0, 13.0, view(dx=80, dy=30), hands=1, face=BBox(0.05, 0.3, 0.2, 0.6))
    assert moved[-1] == FramingPhase.MOVED
    state = gate.update(frame(13.0, view(dx=80, dy=30)), fused(13.0, face=BBox(0.05, 0.3, 0.2, 0.6)))
    assert not state.monitoring
    assert state.message is not None
    assert state.message.startswith("The camera moved")
    assert "left edge" in state.message
    assert run(gate, 13.2, 14.4, view(), hands=1)[-1] == FramingPhase.OK  # put back: resumes


def test_a_new_well_framed_view_becomes_the_reference() -> None:
    gate = FramingGate()
    run(gate, 0.0, 3.0, view(), hands=1)
    assert run(gate, 3.0, 6.0, view(dx=100), hands=1)[-1] == FramingPhase.MOVED
    t = FramingThresholds()
    phases = run(gate, 6.0, 6.0 + t.rebase_s + 1.0, view(dx=100), hands=1)
    assert phases[-1] == FramingPhase.OK
    assert run(gate, 12.0, 15.0, view(dx=100), hands=1)[-1] == FramingPhase.OK  # the new normal


def test_a_long_pause_times_out_and_the_start_check_too() -> None:
    t = FramingThresholds(start_timeout_s=2.0, pause_timeout_s=3.0)
    gate = FramingGate(t)
    assert run(gate, 0.0, 2.6, view(), face=None)[-1] == FramingPhase.OK  # started regardless
    assert run(gate, 2.6, 5.0, view(dx=100), face=None)[-1] == FramingPhase.MOVED
    assert run(gate, 5.0, 8.4, view(dx=100), face=None)[-1] == FramingPhase.OK  # never stuck


def test_a_resolution_change_is_a_move() -> None:
    gate = FramingGate()
    run(gate, 0.0, 3.0, view(), hands=1)
    small = cv2.resize(view(), (320, 240))
    assert run(gate, 3.0, 6.0, small, hands=1)[-1] == FramingPhase.MOVED


def test_people_moving_do_not_move_the_camera() -> None:
    gate = FramingGate()
    run(gate, 0.0, 3.0, view(), hands=1)
    image = view()
    image[int(0.2 * H) :, int(0.3 * W) : int(0.7 * W)] = 30  # the person changes completely
    assert set(run(gate, 3.0, 8.0, image, hands=1)) == {FramingPhase.OK}


def test_hands_seen_through_pose_wrists_count() -> None:
    gate = FramingGate()
    state = gate.update(frame(0.0, view()), fused(0.0, pose=body(wrists=True)))
    assert state.message is None
    state = gate.update(frame(0.2, view()), fused(0.2))
    assert state.message is None  # seen recently


def test_setup_waits_for_good_framing_and_counts_the_hold_up() -> None:
    gate = FramingGate()
    assert set(run(gate, 0.0, 200.0, view(), face=None)) == {FramingPhase.CHECKING}  # never starts alone
    t = FramingThresholds()
    progress = []
    ts = 200.0
    while gate.phase == FramingPhase.CHECKING:
        state = gate.update(frame(ts, view()), fused(ts, hands=1))
        progress.append(state.hold_progress)
        ts = round(ts + 0.2, 3)
    assert progress[0] == 0.0
    assert progress[-2] >= 0.9
    assert progress[:-1] == sorted(progress[:-1])  # the last one is the OK state
    assert ts - 200.0 == pytest.approx(t.hold_s + 0.2, abs=0.21)


def test_leaving_the_range_asks_for_a_readjust_and_keeps_monitoring() -> None:
    gate = FramingGate()
    run(gate, 0.0, 3.0, view(), hands=1)
    edge = BBox(0.02, 0.3, 0.16, 0.55)
    phases = run(gate, 3.0, 5.8, view(), hands=1, face=edge)
    assert set(phases) == {FramingPhase.OK}  # under readjust_after_s: a lean is fine
    state = gate.update(frame(6.2, view()), fused(6.2, face=edge, hands=1))
    assert state.phase == FramingPhase.READJUST
    assert state.monitoring
    assert state.message is not None
    assert state.message.startswith("You're out of the camera range")
    assert "left edge" in state.message
    assert run(gate, 6.4, 7.6, view(), hands=1)[-1] == FramingPhase.READJUST  # not yet held
    assert run(gate, 7.6, 9.0, view(), hands=1)[-1] == FramingPhase.OK


def test_a_missing_face_is_not_a_readjust() -> None:
    gate = FramingGate()
    run(gate, 0.0, 3.0, view(), hands=1)
    assert set(run(gate, 3.0, 20.0, view(), hands=1, face=None)) == {FramingPhase.OK}


def test_framing_status_for_the_setup_screen() -> None:
    gate = FramingGate()
    state = gate.update(frame(0.0, view()), fused(0.0, pose=body(shoulders=False)))
    status = framing_status(state)
    assert status.phase == "checking"
    checks = {c.id: (c.ok, c.required) for c in status.checks}
    assert checks == {
        "face": (True, True),
        "position": (True, True),
        "distance": (True, True),
        "shoulders": (False, True),
        "hands": (False, False),
    }
    t = FramingThresholds()
    assert status.zone == (t.face_x[0], t.face_y[0], t.face_x[1], t.face_y[1])
    assert status.face_height == t.face_height
