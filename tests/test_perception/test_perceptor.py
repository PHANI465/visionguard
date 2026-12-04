from threading import Barrier
from unittest.mock import Mock

import pytest

from backend.config import Settings
from backend.core.testing import make_frame
from backend.core.types import Frame, ObjectsResult
from backend.gaze.face import Faces
from backend.perception import perceptor
from backend.perception.perceptor import DefaultPerceptor


def test_parallelism_and_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    barrier = Barrier(3, timeout=5)
    first = True

    def pose(frame: Frame) -> list[object]:
        if first:
            barrier.wait()
        return []

    def face(frame: Frame) -> Faces:
        if first:
            barrier.wait()
        return Faces(frame.timestamp, frame.width, frame.height, [])

    def objects(frame: Frame) -> ObjectsResult:
        if first:
            barrier.wait()
        return ObjectsResult(frame.sequence, [], [], 2)

    broken = Mock()
    broken.detect.side_effect = objects
    healthy = Mock()
    healthy.detect.side_effect = objects
    factory = Mock(side_effect=[broken, healthy])
    pose_backend = Mock()
    face_backend = Mock()
    pose_backend.detect.side_effect = pose
    face_backend.detect.side_effect = face
    monkeypatch.setattr(perceptor, "MediaPipePoseBackend", lambda _: pose_backend)
    monkeypatch.setattr(perceptor, "MediaPipeFaceBackend", lambda _: face_backend)
    monkeypatch.setattr(perceptor, "YoloObjectDetector", factory)
    p = DefaultPerceptor(Settings())
    try:
        result = p.process(make_frame())
        assert result.signals.person_count == 2
        assert set(result.latency_ms) == {"pose", "face", "objects", "fusion", "total"}
        assert all(0 <= t <= result.latency_ms["total"] for t in result.latency_ms.values())
        first = False
        broken.detect.side_effect = ValueError("tracker lost")
        for i in range(1, 11):
            assert p.process(make_frame(i)).signals.person_count == 0
        broken.close.assert_called_once()
        assert p.process(make_frame(11)).signals.person_count == 2
        assert p.failures == {"objects": 10, "pose": 0, "face": 0}
    finally:
        p.close()
    assert factory.call_count == 2
    healthy.close.assert_called_once()
    pose_backend.close.assert_called_once()
    face_backend.close.assert_called_once()


def test_pose_and_face_failure_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    pose = Mock(side_effect=OSError("weights unavailable"))
    face = Mock()
    face.detect.side_effect = ValueError("bad frame")
    objects = Mock()
    objects.detect.return_value = ObjectsResult(0, [], [], 1)
    monkeypatch.setattr(perceptor, "MediaPipePoseBackend", pose)
    monkeypatch.setattr(perceptor, "MediaPipeFaceBackend", lambda _: face)
    monkeypatch.setattr(perceptor, "YoloObjectDetector", lambda _: objects)
    p = perceptor.build_perceptor(Settings())
    try:
        result = p.process(make_frame())
        assert not result.signals.face_present
        assert result.signals.pose_present
        assert not result.pose.persons
        assert result.signals.person_count == 1
        assert result.sequence == 0
    finally:
        p.close()
