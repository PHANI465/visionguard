from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from mediapipe.tasks.python import vision
from scipy.spatial.transform import Rotation

from backend.config import Settings
from backend.core.testing import make_frame
from backend.core.types import BBox, FloatArray, PersonPose
from backend.gaze.estimator import GazeEstimator, eye_mouth_ratios, head_angles, iris_offset, primary_face
from backend.gaze.face import Face, Faces, MediaPipeFaceBackend


def matrix(yaw: float, pitch: float, roll: float) -> FloatArray:
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = Rotation.from_euler("ZYX", [-roll, yaw, -pitch], degrees=True).as_matrix()
    return m


def geometry() -> FloatArray:
    xy = np.zeros((478, 3), np.float32)
    for left, right, top, bottom, iris in ((33, 133, 159, 145, 468), (362, 263, 386, 374, 473)):
        xy[left, 0], xy[right, 0] = 0.2, 0.6
        xy[top, 1], xy[bottom, 1] = 0.3, 0.5
        xy[iris : iris + 5, :2] = [0.4, 0.4]
    for i in (160, 158, 385, 387):
        xy[i, 1] = 0.3
    for i in (144, 153, 380, 373):
        xy[i, 1] = 0.4
    xy[308, 0] = 0.4
    for i in (14, 87, 317):
        xy[i, 1] = 0.24
    return xy


def faces(ts: float, yaw: float, pitch: float = 0) -> Faces:
    return Faces(ts, 100, 100, [Face(geometry(), BBox(0.1, 0.1, 0.7, 0.8), matrix(yaw, pitch, 0), 0)])


def test_geometry() -> None:
    assert head_angles(matrix(25, -15, 12)) == pytest.approx((25, -15, 12), abs=1e-5)
    assert head_angles(matrix(90, 20, 0)) == pytest.approx((90, 20, 0), abs=1e-5)
    xy = geometry()[:, :2]
    assert eye_mouth_ratios(xy) == pytest.approx((0.25, 0.6))
    assert iris_offset(xy) == pytest.approx((0, 0), abs=1e-6)
    xy[468:478] = [0.7, 0.35]
    assert iris_offset(xy) == pytest.approx((1, 0.5))


def test_baseline() -> None:
    estimator = GazeEstimator(Settings(baseline_window_seconds=2))
    for ts, angle in ((0, 7), (0.2, 8), (0.4, 8), (0.6, 8), (0.8, 7)):
        result = estimator.update(faces(ts, angle), 0)
        assert result.gaze_region == 4
    assert not estimator.update(Faces(2, 100, 100, []), 1).face_detected
    assert estimator.update(faces(100, 60), 2).off_screen
    result = estimator.update(faces(101, 25), 3)
    assert result.gaze_region == 5
    assert not result.off_screen
    assert result.stability is not None
    assert 0 < result.stability < 1
    looking_up = faces(102, -20, 25)
    looking_up.faces[0].blink = 0.75
    result = estimator.update(looking_up, 4)
    assert result.gaze_region == 0
    assert result.off_screen
    assert result.eyes_closed
    result = estimator.update(faces(103, 8, -30), 5)
    assert result.gaze_region == 7
    assert result.off_screen


def test_primary_face_and_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    task = Mock()
    monkeypatch.setattr(vision.FaceLandmarker, "create_from_options", lambda _: task)
    raw = task.detect_for_video.return_value
    raw.face_landmarks = [[SimpleNamespace(x=x, y=y, z=z) for x, y, z in geometry()]]
    raw.facial_transformation_matrixes = [matrix(0, 0, 0)]
    raw.face_blendshapes = [[SimpleNamespace(category_name="eyeBlinkLeft", score=0.8)]]
    backend = MediaPipeFaceBackend(Settings())
    sample = backend.detect(make_frame())
    assert sample.faces[0].blink == pytest.approx(0.4)
    small = Face(geometry(), BBox(0.7, 0.7, 0.9, 0.9), matrix(0, 0, 0), 0)
    sample.faces.append(small)
    kp = np.zeros((33, 4), np.float32)
    kp[0] = [0.8, 0.8, 0, 1]
    pose = PersonPose(kp, None, 1)
    assert primary_face(sample.faces, pose) is small
    assert primary_face(sample.faces, None) is sample.faces[0]
    backend.close()
    task.close.assert_called_once()


def test_turned_start_cannot_calibrate_as_center() -> None:
    estimator = GazeEstimator(Settings())
    for i in range(20):
        assert estimator.update(faces(i, 55), i).off_screen
    assert not estimator.update(faces(21, 0), 21).off_screen
    head = np.zeros((33, 4), dtype=np.float32)
    head[[0, 7, 8]] = [[0.78, 0.4, 0, 1], [0.4, 0.4, 0, 1], [0.6, 0.4, 0, 1]]
    profile = estimator.update(Faces(22, 640, 480, []), 22, PersonPose(head, None, 1))
    assert profile.off_screen
    assert not profile.face_detected
