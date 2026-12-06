from uuid import uuid4

import numpy as np
import pytest

from backend.core.features import FEATURE_INDEX
from backend.core.testing import make_frame
from backend.core.types import (
    BBox,
    GazeResult,
    ObjectClass,
    ObjectDetection,
    ObjectsResult,
    PersonPose,
    PoseResult,
    SeverityLevel,
)
from backend.perception.draw import draw_overlay
from backend.perception.fusion import fuse
from backend.perception.overlay import to_overlay_event
from backend.pose.features import compute_pose_features


def test_fusion_layout_and_overlay() -> None:
    frame = make_frame(5)
    points = np.random.default_rng(42).random((33, 4), dtype=np.float32)
    points[:, 3] = 1
    points[11, :3], points[12, :3] = [0.7, 0.4, 0.1], [0.3, 0.4, 0.1]
    points[21, :2] = [0.455, 0.5]
    person = PersonPose(points, BBox(0.2, 0.1, 0.8, 0.9), 0.92, 7)
    pose = PoseResult(5, [person], compute_pose_features(person))
    gaze = GazeResult(
        5, True, 2, BBox(0.5, 0.3, 0.6, 0.4), 135, -100, 27, (0.2, -0.7), 2, True, 0.9, 0.3, 0.6, False
    )
    detections = [
        ObjectDetection(
            label,
            label.value,
            0.95 - i * 0.03,
            # A second screen must be near (wide) to count; see FusionThresholds.min_screen_width.
            BBox(0.3, 0.4, 0.7, 0.7) if label == ObjectClass.SECOND_SCREEN else BBox(0.46, 0.49, 0.5, 0.53),
            i,
        )
        for i, label in enumerate(ObjectClass)
        if label != ObjectClass.PERSON
    ]
    detections.append(ObjectDetection(ObjectClass.PHONE, "cell phone", 0.3, BBox(0, 0, 0.1, 0.1)))
    objects = ObjectsResult(5, detections, [], 6)
    fused = fuse(pose, gaze, objects, frame, confidence=0.5)
    assert fused.vector.dtype == np.float32
    expected: dict[str, float] = {}
    for i, (x, y, z, _) in enumerate(points):
        expected.update(
            {f"pose_{i}_x": (x - 0.5) / 0.4, f"pose_{i}_y": (y - 0.4) / 0.4, f"pose_{i}_z": z / 0.4}
        )
    expected.update(
        pose_present=1,
        face_present=1,
        iris_dx=0.2,
        iris_dy=-0.7,
        head_yaw=1,
        head_pitch=-1,
        head_roll=0.3,
        ear=0.3,
        mar=0.6,
        # Six person boxes and two faces, but one body: boxes and faces never add people.
        extra_persons=0,
    )
    for label in ("phone", "book", "second_screen", "cheat_sheet", "earbuds"):
        expected["obj_" + label] = max(obj.confidence for obj in detections if obj.label.value == label)
    assert expected.keys() == FEATURE_INDEX.keys()
    for name, value in expected.items():
        assert fused.vector[FEATURE_INDEX[name]] == pytest.approx(value, abs=1e-6)
    sig = fused.signals
    assert sig.phone_near_hand
    assert sig.phone_near_face
    assert sig.mouth_open
    assert sig.person_count == 1
    assert sig.face_count == 1
    assert fused.gaze.face_count == 2  # snapshot blurring still sees every face
    assert sig.presence == "present"
    assert sig.gaze_off_screen
    assert all(
        (
            sig.phone_visible,
            sig.book_visible,
            sig.cheat_sheet_visible,
            sig.second_screen_visible,
            sig.earbuds_visible,
            sig.unauthorized_device_visible,
        )
    )
    output = to_overlay_event(uuid4(), fused, 0.8, SeverityLevel.HIGH).model_dump(mode="json")
    assert output["sequence"] == 5
    assert output["face"]["off_screen"]
    assert output["persons"][0]["keypoints"] == points[:, [0, 1, 3]].tolist()
    assert output["objects"][0]["bbox"] == [0.46, 0.49, 0.5, 0.53]
    image = draw_overlay(frame.image, fused, 0.8)
    assert not frame.image.any()
    assert image.any()
    assert image.shape == frame.image.shape


def test_missing_and_low_confidence() -> None:
    frame = make_frame()
    pose = PoseResult(0, [], None)
    gaze = GazeResult(0, False)
    objects = ObjectsResult(0, [], [], 0)
    empty = fuse(pose, gaze, objects, frame)
    assert np.count_nonzero(empty.vector) == 0
    assert not empty.signals.phone_near_face
    objects.detections.append(ObjectDetection(ObjectClass.PHONE, "cell phone", 0.34, BBox(0, 0, 1, 1)))
    assert not fuse(pose, gaze, objects, frame, confidence=0.35).signals.phone_visible


def test_presence_requires_corroboration_and_survives_a_turn() -> None:
    frame = make_frame()
    pose = PoseResult(0, [PersonPose(np.ones((33, 4), np.float32), BBox(0.2, 0.2, 0.9, 0.9), 0.8)], None)
    gaze = GazeResult(0, False)
    empty = ObjectsResult(0, [], [], 0)
    chair = fuse(pose, gaze, empty, frame)
    assert not chair.signals.pose_present
    assert chair.signals.person_count == 0
    assert not chair.vector.any()
    body = ObjectDetection(ObjectClass.PERSON, "person", 0.9, BBox(0.1, 0.1, 0.8, 0.9))
    sideways = fuse(PoseResult(0, [], None), gaze, ObjectsResult(0, [], [body], 1), frame)
    assert sideways.signals.pose_present
    assert sideways.signals.person_count == 1
    assert sideways.vector[FEATURE_INDEX["pose_present"]] == 0


@pytest.mark.parametrize(
    ("label", "signal"), [(ObjectClass.PHONE, "phone_visible"), (ObjectClass.BOOK, "book_visible")]
)
def test_partial_object_recognition_without_invented_box(label: ObjectClass, signal: str) -> None:
    from backend.objects.region import RegionObjects

    raw = RegionObjects(0, [], [], 1, {label: 0.9})
    fused = fuse(PoseResult(0, [], None), GazeResult(0, False), raw, make_frame())
    assert getattr(fused.signals, signal)
    assert fused.vector[FEATURE_INDEX[f"obj_{label.value}"]] == pytest.approx(0.9)
    assert not fused.signals.phone_near_hand
    assert not fused.signals.phone_near_face


def test_distant_background_screens_are_not_second_screens() -> None:
    frame = make_frame()
    far = ObjectDetection(ObjectClass.SECOND_SCREEN, "tv", 0.6, BBox(0.62, 0.57, 0.7, 0.71))
    near = ObjectDetection(ObjectClass.SECOND_SCREEN, "laptop", 0.6, BBox(0.6, 0.4, 0.95, 0.9))
    empty = (PoseResult(0, [], None), GazeResult(0, False))
    assert not fuse(*empty, ObjectsResult(0, [far], [], 0), frame).signals.second_screen_visible
    assert fuse(*empty, ObjectsResult(0, [far, near], [], 0), frame).signals.second_screen_visible


def _body(x: float, shoulders_visible: bool = True) -> PersonPose:
    points = np.zeros((33, 4), np.float32)
    points[11] = (x - 0.1, 0.5, 0, 1 if shoulders_visible else 0.2)
    points[12] = (x + 0.1, 0.5, 0, 1)
    return PersonPose(points, BBox(x - 0.2, 0.2, x + 0.2, 0.95), 0.9)


def test_a_second_person_needs_a_body() -> None:
    frame = make_frame()
    page = ObjectDetection(ObjectClass.PERSON, "person", 0.8, BBox(0.6, 0.3, 0.8, 0.6))
    subject = ObjectDetection(ObjectClass.PERSON, "person", 0.9, BBox(0.1, 0.1, 0.5, 0.95))
    boxes = ObjectsResult(0, [], [subject, page], 2)
    two_faces = GazeResult(0, True, 2)
    paper = fuse(PoseResult(0, [_body(0.3), _body(0.7, False)], None), two_faces, boxes, frame)
    assert (paper.signals.person_count, paper.signals.face_count) == (1, 1)
    visitor = fuse(PoseResult(0, [_body(0.3), _body(0.7)], None), two_faces, boxes, frame)
    assert (visitor.signals.person_count, visitor.signals.face_count) == (2, 2)
    nobody = fuse(PoseResult(0, [], None), GazeResult(0, False), ObjectsResult(0, [], [], 0), frame)
    assert (nobody.signals.person_count, nobody.signals.presence) == (0, "absent")


def test_overlay_posture_labels_standing_people_and_the_primary() -> None:
    from backend.core.types import PresenceState, TrackedPerson

    fused = fuse(
        PoseResult(0, [_body(0.3)], None), GazeResult(0, True, 1), ObjectsResult(0, [], [], 1), make_frame()
    )
    fused.signals.posture = "slouching"
    seated = TrackedPerson(1, BBox(0.1, 0.2, 0.5, 0.95), PresenceState.PRESENT, is_primary=True, pose_index=0)
    standing = TrackedPerson(2, BBox(0.6, 0.0, 0.9, 1.0), PresenceState.AWAY, standing=True)
    other = TrackedPerson(3, BBox(0.5, 0.5, 0.6, 0.9), PresenceState.AWAY)
    fused.people = [seated, standing, other]
    persons = to_overlay_event(uuid4(), fused, 0, SeverityLevel.NONE).persons
    assert [person.posture for person in persons] == ["slouching", "standing", None]


def test_tracker_input_drops_a_held_page_but_keeps_a_visitor() -> None:
    from backend.perception.fusion import plausible_observations
    from backend.tracking.association import Observation

    subject = ObjectDetection(ObjectClass.PERSON, "person", 0.9, BBox(0.1, 0.1, 0.6, 0.95), 1)
    page = ObjectDetection(ObjectClass.PERSON, "person", 0.7, BBox(0.25, 0.3, 0.45, 0.8), 2)
    small = ObjectDetection(ObjectClass.PERSON, "person", 0.9, BBox(0.7, 0.6, 0.8, 0.8), 3)
    visitor = ObjectDetection(ObjectClass.PERSON, "person", 0.9, BBox(0.62, 0.0, 0.98, 0.98), 4)
    poses = [_body(0.35), _body(0.3, False)]
    candidates = [
        Observation(subject.bbox, 1, 0),
        Observation(page.bbox, 2, 1),  # a pose without shoulders: not a body
        Observation(small.bbox, 3),
        Observation(visitor.bbox, 4),
    ]
    kept = plausible_observations(candidates, [subject, page, small, visitor], poses)
    assert [item.track_id for item in kept] == [1, 4]
