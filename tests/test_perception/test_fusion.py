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
        ObjectDetection(label, label.value, 0.95 - i * 0.03, BBox(0.46, 0.49, 0.5, 0.53), i)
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
        extra_persons=1,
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
    assert sig.person_count == 6
    assert sig.face_count == 2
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
