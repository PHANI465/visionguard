import numpy as np

from backend.core.types import BBox, PersonPose
from backend.core.types import PoseLandmark as L
from backend.perception.standing import StandingDetector

FPS = 5


def pose(shoulder_y: float, *, nose: bool = True, shoulders: bool = True) -> PersonPose:
    points = np.zeros((33, 4), np.float32)
    points[L.LEFT_SHOULDER] = (0.4, shoulder_y, 0, 1 if shoulders else 0)
    points[L.RIGHT_SHOULDER] = (0.6, shoulder_y, 0, 1 if shoulders else 0)
    points[L.NOSE] = (0.5, shoulder_y - 0.2, 0, 1 if nose else 0)
    return PersonPose(points, BBox(0.3, 0.1, 0.7, 0.95), 1)


def run(
    detector: StandingDetector, start: float, seconds: float, item: PersonPose | None, seated: bool
) -> bool:
    state = False
    for i in range(int(seconds * FPS)):
        state = detector.update(start + i / FPS, 1, item, seated)
    return state


def test_standing_up_is_a_large_shoulder_rise_after_a_seated_baseline() -> None:
    detector = StandingDetector()
    assert not run(detector, 0, 3, pose(0.70), seated=True)
    assert not run(detector, 3, 2, pose(0.66), seated=True)  # a stretch: 0.2 shoulder widths
    assert run(detector, 5, 1, pose(0.55), seated=True)  # 0.75 widths up, held 0.6 s
    assert run(detector, 6, 2, None, seated=False)  # no pose: hold the state
    assert run(detector, 8, 0.8, pose(0.70), seated=True)  # sitting needs 1 s to clear
    assert not run(detector, 9, 1.2, pose(0.70), seated=True)


def test_head_out_of_frame_needs_a_smaller_rise_and_no_baseline_means_no_standing() -> None:
    detector = StandingDetector()
    assert not run(detector, 0, 1, pose(0.2), seated=True)  # no 2 s baseline yet
    detector = StandingDetector()
    run(detector, 0, 3, pose(0.70), seated=True)
    assert not run(detector, 3, 1, pose(0.64, nose=True), seated=True)
    assert run(detector, 4, 1, pose(0.64, nose=False), seated=True)  # 0.3 widths, head gone


def test_a_new_primary_starts_a_new_baseline() -> None:
    detector = StandingDetector()
    run(detector, 0, 3, pose(0.70), seated=True)
    assert run(detector, 3, 1, pose(0.5), seated=True)
    assert not detector.update(4.2, 2, pose(0.5), True)
