from dataclasses import replace
from threading import Barrier
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest

from backend.config import Settings
from backend.core.events import PhoneEpisodeEvent
from backend.core.testing import make_frame
from backend.core.types import (
    BBox,
    Frame,
    HandObservation,
    ObjectClass,
    ObjectDetection,
    ObjectsResult,
    PersonPose,
    SeverityLevel,
)
from backend.gaze.face import Faces
from backend.objects.region import RegionObjects
from backend.perception import perceptor
from backend.perception.overlay import to_overlay_event
from backend.perception.perceptor import DefaultPerceptor


@pytest.mark.parametrize("tracking_enabled", [False, True])
def test_parallelism_and_recovery(monkeypatch: pytest.MonkeyPatch, tracking_enabled: bool) -> None:
    barrier = Barrier(4, timeout=5)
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

    def hands(frame: Frame) -> list[HandObservation]:
        if first:
            barrier.wait()
        return []

    broken = Mock()
    broken.detect.side_effect = objects
    healthy = Mock()
    healthy.detect.side_effect = objects
    factory = Mock(side_effect=[broken, healthy])
    pose_backend = Mock()
    face_backend = Mock()
    pose_backend.detect.side_effect = pose
    face_backend.detect.side_effect = face
    hand_backend = Mock()
    hand_backend.detect.side_effect = hands
    monkeypatch.setattr(perceptor, "MediaPipePoseBackend", lambda _: pose_backend)
    monkeypatch.setattr(perceptor, "MediaPipeFaceBackend", lambda _: face_backend)
    monkeypatch.setattr(perceptor, "MediaPipeHandBackend", lambda _: hand_backend)
    monkeypatch.setattr(perceptor, "YoloObjectDetector", factory)
    p = DefaultPerceptor(Settings(people_tracking_enabled=tracking_enabled))
    try:
        result = p.process(make_frame())
        # Two person boxes and no pose: someone is there (1), but boxes never add a second person.
        assert result.signals.person_count == 1
        stages = {"pose", "face", "objects", "hands", "fusion", "total"}
        assert set(result.latency_ms) == (stages | {"tracking"} if tracking_enabled else stages)
        assert all(0 <= t <= result.latency_ms["total"] for t in result.latency_ms.values())
        first = False
        broken.detect.side_effect = ValueError("tracker lost")
        for i in range(1, 11):
            assert p.process(make_frame(i)).signals.person_count == 0
        broken.close.assert_called_once()
        assert p.process(make_frame(11)).signals.person_count == 1
        assert p.failures == {"objects": 10, "pose": 0, "face": 0, "hands": 0}
    finally:
        p.close()
    assert factory.call_count == 2
    healthy.close.assert_called_once()
    pose_backend.close.assert_called_once()
    face_backend.close.assert_called_once()
    hand_backend.close.assert_called_once()


def test_pose_and_face_failure_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    pose = Mock(side_effect=OSError("weights unavailable"))
    face = Mock()
    face.detect.side_effect = ValueError("bad frame")
    objects = Mock()
    objects.detect.return_value = ObjectsResult(0, [], [], 1)
    monkeypatch.setattr(perceptor, "MediaPipePoseBackend", pose)
    monkeypatch.setattr(perceptor, "MediaPipeFaceBackend", lambda _: face)
    monkeypatch.setattr(perceptor, "YoloObjectDetector", lambda _: objects)
    p = perceptor.build_perceptor(Settings(people_tracking_enabled=False))
    try:
        result = p.process(make_frame())
        assert not result.signals.face_present
        assert result.signals.pose_present
        assert not result.pose.persons
        assert result.signals.person_count == 1
        assert result.sequence == 0
    finally:
        p.close()


def test_primary_pose_and_phone_evidence_follow_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    subject, visitor = BBox(0.10, 0.20, 0.36, 0.95), BBox(0.42, 0.05, 0.84, 0.95)
    first_pose = PersonPose(np.zeros((33, 4), dtype=np.float32), subject, 1)
    visitor_pose = PersonPose(np.zeros((33, 4), dtype=np.float32), visitor, 1)
    enrolled = ObjectDetection(ObjectClass.PERSON, "person", 0.8, subject, 1)
    other = ObjectDetection(ObjectClass.PERSON, "person", 0.9, visitor, 2)
    phone = ObjectDetection(ObjectClass.PHONE, "cell phone", 0.9, BBox(0.55, 0.12, 0.6, 0.22))

    def detect_objects(frame: Frame) -> ObjectsResult:
        if frame.sequence < 20:
            return RegionObjects(frame.sequence, [], [enrolled], 1, {ObjectClass.PHONE: 0.9})
        if frame.sequence in (20, 21) or frame.sequence >= 27:
            return RegionObjects(frame.sequence, [phone], [other, enrolled], 2, {ObjectClass.PHONE: 0.9})
        return RegionObjects(frame.sequence, [phone], [other], 1, {ObjectClass.PHONE: 0.9})

    objects = Mock()
    objects.detect.side_effect = detect_objects
    pose = Mock()
    pose.detect.side_effect = lambda frame: (
        [first_pose]
        if frame.sequence < 20
        else [visitor_pose, first_pose]
        if frame.sequence == 20
        else [first_pose]
        if frame.sequence == 21 or frame.sequence >= 27
        else [visitor_pose]
    )
    faces = Mock()
    faces.detect.side_effect = lambda frame: Faces(frame.timestamp, frame.width, frame.height, [])
    monkeypatch.setattr(perceptor, "MediaPipePoseBackend", lambda _: pose)
    monkeypatch.setattr(perceptor, "MediaPipeFaceBackend", lambda _: faces)
    detector = DefaultPerceptor(Settings(), object_factory=lambda: objects)
    session = uuid4()
    detector.bind_tracking(session)

    def run(sequence: int):
        return detector.process(make_frame(sequence, sequence / 5, 32, 32))

    try:
        events = []
        for i in range(20):
            fused = run(i)
            events.extend(detector.take_tracking_events())
        assert fused.signals.phone_visible
        assert fused.signals.phone_interaction == "holding"
        assert any(event.type == "phone_episode" for event in events)
        fused = run(20)
        assert fused.pose.persons[0] is first_pose
        primary = next(person for person in fused.people if person.is_primary)
        assert primary.person_id == 1
        # The original subject retains their own confirmed phone through its hold window.
        assert fused.signals.phone_visible
        assert fused.signals.phone_interaction == "holding"
        fused = run(21)
        # The visitor has no pose this frame, but a confident, tall box beside the subject is a person.
        assert fused.signals.person_count == 2
        assert not detector.take_tracking_events()
        overlay = to_overlay_event(session, fused, 0, SeverityLevel.NONE)
        assert all(person.track_id != 2 for person in overlay.persons)
        assert any(item.track_id == 2 for item in overlay.objects)
        subject = next(person for person in overlay.persons if person.track_id == 1)
        assert subject.seat == 1
        assert subject.posture == "unknown"  # the primary's pose posture; zero keypoints
        assert fused.signals.presence == "present"
        for i in range(22, 26):
            fused = run(i)
        assert not fused.signals.pose_present
        assert fused.signals.person_count == 1
        assert not fused.signals.subject_mismatch
        assert not fused.vector.any()
        assert not any(person.is_primary for person in fused.people)
        # The enrolled subject is out of frame while the visitor sits elsewhere.
        assert fused.signals.presence == "absent"
        fused = run(27)
        assert any(person.is_primary for person in fused.people)
        assert not fused.signals.phone_visible
        assert fused.signals.phone_interaction == "none"
        for i in range(28, 32):
            fused = run(i)
        overlay = to_overlay_event(session, fused, 0, SeverityLevel.NONE)
        box_only = next(person for person in overlay.persons if person.track_id == 2)
        assert box_only.person_id == 2
        assert box_only.keypoints == []
        assert box_only.posture is None
        # A phone high in a box-only track is not a call: there is no ear to put it against.
        assert box_only.phone == "holding"
        (ended,) = (event for event in detector.finish_tracking() if isinstance(event, PhoneEpisodeEvent))
        assert (ended.event, ended.person_id) == ("ended", 1)
        assert ended.ended_at == ended.timestamp
        assert detector.finish_tracking() == []
    finally:
        detector.close()


def test_identity_uncertainty_keeps_nearest_subject_signals() -> None:
    from backend.core.types import FusedFeatures
    from backend.gaze.face import Face

    p = DefaultPerceptor(Settings())
    primary = BBox(0.1, 0.1, 0.4, 0.9)
    remote = BBox(0.55, 0.05, 0.98, 0.95)
    first = ObjectDetection(ObjectClass.PERSON, "person", 0.8, primary, 1)
    uncertain = ObjectDetection(ObjectClass.PERSON, "person", 0.8, primary, 2)
    larger = ObjectDetection(ObjectClass.PERSON, "person", 0.9, remote, 3)
    pose = PersonPose(np.zeros((33, 4), dtype=np.float32), primary, 1)
    other = PersonPose(np.zeros((33, 4), dtype=np.float32), remote, 1)
    face = Face(
        np.zeros((478, 3), dtype=np.float32), BBox(0.18, 0.15, 0.28, 0.25), np.eye(4, dtype=np.float32), 0
    )

    def apply(ts: float, boxes: list[ObjectDetection], appearance: np.ndarray) -> FusedFeatures:
        frame = make_frame(sequence=int(ts * 5), timestamp=ts, width=16, height=16)
        subject_poses = [other, pose] if len(boxes) == 2 else [pose] if boxes else []
        return p.process_detections(
            frame,
            subject_poses,
            Faces(ts, 16, 16, [face] if boxes else []),
            ObjectsResult(frame.sequence, [], boxes, len(boxes)),
            appearance={item.bbox: appearance for item in boxes},
        )

    enrolled = np.array([1.0, 0.0], dtype=np.float32)
    ambiguous = np.array([0.75, 0.66], dtype=np.float32)
    try:
        apply(0, [first], enrolled)
        apply(0.2, [first], enrolled)
        (confirmed,) = apply(1.5, [replace(first, track_id=4)], enrolled).people
        assert confirmed.person_id == 1
        apply(2.2, [], enrolled)
        apply(4.0, [larger, uncertain], ambiguous)
        fused = apply(4.2, [larger, uncertain], ambiguous)
        assert fused.people == []
        assert fused.signals.pose_present
        assert fused.signals.face_present
        assert fused.gaze.face_bbox == face.bbox
        assert fused.pose.persons[0] is pose
        assert not fused.signals.subject_mismatch
        assert not p.take_tracking_events()
    finally:
        p.close()


def test_only_subject_keeps_a2_evidence_outside_the_person_box() -> None:
    source = DefaultPerceptor(Settings())
    body = BBox(0.1, 0.1, 0.4, 0.85)
    subject = ObjectDetection(ObjectClass.PERSON, "person", 0.8, body, 1)
    phone = ObjectDetection(ObjectClass.PHONE, "cell phone", 0.8, BBox(0.45, 0.69, 0.5, 0.8))

    def process(ts: float, raw: list[ObjectDetection]):
        frame = make_frame(sequence=int(ts * 5), timestamp=ts, width=8, height=8)
        return source.process_detections(
            frame, [], Faces(ts, 8, 8, []), ObjectsResult(frame.sequence, raw, [subject], 1), appearance={}
        )

    try:
        assert process(0.0, [phone]).signals.phone_visible
        assert process(0.2, [phone]).signals.phone_visible
        assert process(0.4, []).signals.phone_visible
        assert process(0.6, [phone]).signals.phone_visible
        assert process(0.8, [phone]).signals.phone_visible
        assert process(1.4, []).signals.phone_visible
        assert not process(2.0, []).signals.phone_visible
    finally:
        source.close()


def test_secondary_episode_uses_its_held_evidence() -> None:
    source = DefaultPerceptor(Settings())
    primary = ObjectDetection(ObjectClass.PERSON, "person", 0.9, BBox(0.1, 0.1, 0.4, 0.95), 1)
    visitor = ObjectDetection(ObjectClass.PERSON, "person", 0.8, BBox(0.6, 0.1, 0.9, 0.95), 2)
    phone = ObjectDetection(ObjectClass.PHONE, "cell phone", 0.9, BBox(0.65, 0.55, 0.7, 0.65))
    events = []
    try:
        for sequence in range(19):
            time = sequence / 5
            frame = make_frame(sequence, time, 8, 8)
            raw = [phone] if 8 <= sequence <= 16 else []
            fused = source.process_detections(
                frame,
                [],
                Faces(time, 8, 8, []),
                ObjectsResult(sequence, raw, [primary, visitor], 2),
                appearance={},
            )
            events.extend(source.take_tracking_events())
        assert not fused.signals.phone_visible
        assert fused.people[1].phone == "holding"
        (started,) = [event for event in events if event.type == "phone_episode"]
        assert started.person_id == 2
        assert started.event == "started"
    finally:
        source.close()
