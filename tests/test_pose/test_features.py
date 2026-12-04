from math import inf
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from mediapipe.tasks.python import vision

from backend.config import Settings
from backend.core.testing import make_frame
from backend.core.types import BBox, PersonPose, Posture
from backend.pose.backend import MediaPipePoseBackend, VideoClock
from backend.pose.features import compute_pose_features


def skeleton() -> PersonPose:
    kp = np.zeros((33, 4), dtype=np.float32)
    for i, x, y in (
        (0, 0.5, 0.2),
        (7, 0.4, 0.2),
        (8, 0.6, 0.2),
        (11, 0.4, 0.4),
        (12, 0.6, 0.4),
        (23, 0.4, 0.8),
        (24, 0.6, 0.8),
    ):
        kp[i] = [x, y, 0, 1]
    return PersonPose(kp, None, 1)


def test_features() -> None:
    p = skeleton()
    kp = p.keypoints
    f = compute_pose_features(p)
    assert f.posture == Posture.UPRIGHT
    assert (f.shoulder_angle_deg, f.torso_lean_deg, f.body_yaw_proxy) == (0, 0, 0)
    assert f.left_hand_face_dist == inf
    kp[13] = [0.25, 0.4, 0, 1]
    kp[15] = [0.1, 0.4, 0, 1]
    kp[16] = [0.58, 0.2, 0, 1]
    f = compute_pose_features(p)
    assert f.hand_near_ear
    assert f.hand_near_face
    assert f.reaching
    assert f.left_arm_extension == pytest.approx(1)
    assert f.right_hand_face_dist == pytest.approx(0.4)
    kp[16, 3] = 0
    kp[19] = [0.5, 0.2, 0, 1]
    f = compute_pose_features(p)
    assert f.hand_near_face
    assert not f.hand_near_ear
    kp[11, 2] = 0.2
    assert compute_pose_features(p).posture == Posture.TURNING
    kp[11, 2] = 0
    kp[23:25, 0] += 0.3
    assert compute_pose_features(p).posture == Posture.SLOUCHING
    kp[23:25, 3] = 0
    kp[0, 1] = 0.39
    assert compute_pose_features(p).posture == Posture.SLOUCHING
    kp[11, 3] = 0
    assert compute_pose_features(p).posture == Posture.UNKNOWN


def test_pose_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    task = Mock()
    monkeypatch.setattr(vision.PoseLandmarker, "create_from_options", lambda _: task)
    landmarks = [
        [
            SimpleNamespace(x=float(x), y=float(y), z=0.0, visibility=float(v))
            for x, y, _, v in skeleton().keypoints
        ],
        [SimpleNamespace(x=0, y=0, z=0, visibility=0)] * 33,
    ]
    task.detect_for_video.return_value.pose_landmarks = landmarks
    pose = MediaPipePoseBackend(Settings())
    people = pose.detect(make_frame())
    assert people[0].bbox
    assert people[0].bbox.to_list() == pytest.approx([0.38, 0.14, 0.62, 0.86])
    assert people[1].bbox is None
    pose.close()
    task.close.assert_called_once()
    clock = VideoClock()
    assert [clock.milliseconds(t) for t in (1, 1, 0.8, 2)] == [1000, 1001, 1002, 2000]


def test_two_body_regions_with_same_head_are_one_person() -> None:
    from backend.pose.backend import distinct_poses

    p = skeleton()
    p.bbox = BBox(0.1, 0.1, 0.9, 0.95)
    duplicate = PersonPose(p.keypoints.copy(), BBox(0.3, 0.3, 0.8, 0.9), 0.8)
    separate = PersonPose(p.keypoints.copy(), BBox(0.5, 0.1, 1, 0.95), 0.9)
    separate.keypoints[:, 0] += 0.4
    result = distinct_poses([p, duplicate, separate], make_frame())
    assert len(result) == 2
    assert any(person is separate for person in result)
