from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Generic, Protocol, TypeVar
from uuid import UUID

import structlog

from backend.config import Settings
from backend.core.events import PersonEvent, PhoneEpisodeEvent
from backend.core.protocols import Perceptor
from backend.core.types import (
    BBox,
    FloatArray,
    Frame,
    FusedFeatures,
    GazeResult,
    ObjectClass,
    ObjectDetection,
    ObjectsResult,
    PersonPose,
    PhoneInteraction,
    PoseResult,
    TrackedPerson,
)
from backend.gaze.estimator import GazeEstimator, head_angles
from backend.gaze.face import Faces, MediaPipeFaceBackend
from backend.objects.detector import EvidenceHold, YoloObjectDetector
from backend.perception.fusion import fuse
from backend.pose.backend import MediaPipePoseBackend
from backend.pose.features import compute_pose_features
from backend.tracking.appearance import AppearanceEmbedder, AppearanceWorker, HistogramEmbedder
from backend.tracking.association import fraction_inside, observations
from backend.tracking.people import PeopleTracker
from backend.tracking.phone import PhoneEpisodes, PhoneThresholds, handheld_owners, interaction

TrackingEvent = PersonEvent | PhoneEpisodeEvent
TRACKER = Path(__file__).resolve().parents[1] / "tracking" / "bytetrack.yaml"
HANDHELDS = frozenset((ObjectClass.PHONE, ObjectClass.BOOK))

log = structlog.get_logger(__name__)
T = TypeVar("T", covariant=True)
U = TypeVar("U")
V = TypeVar("V")


@dataclass(frozen=True)
class RecoveryLimits:
    consecutive_failures: int = 10


class Detector(Protocol[T]):
    def detect(self, frame: Frame) -> T: ...
    def close(self) -> None: ...


class _Branch(Generic[U]):
    def __init__(self, name: str, factory: Callable[[], Detector[U]]) -> None:
        self.name = name
        self.factory = factory
        self.backend: Detector[U] | None = None
        self.failures = self.consecutive = 0

    def infer(self, frame: Frame) -> U:
        if self.backend is None:
            self.backend = self.factory()
        return self.backend.detect(frame)

    def run(self, process: Callable[[], V], empty: V) -> tuple[V, float]:
        start = perf_counter()
        try:
            result = process()
            self.consecutive = 0
        except Exception:
            self.consecutive += 1
            self.failures += 1
            log.exception("perception_branch_failed", branch=self.name, consecutive=self.consecutive)
            if self.consecutive >= RecoveryLimits().consecutive_failures:
                self.close()
                self.consecutive = 0
            result = empty
        return result, (perf_counter() - start) * 1000

    def close(self) -> None:
        if self.backend is not None:
            try:
                self.backend.close()
            except Exception:
                log.exception("perception_branch_close_failed", branch=self.name)
            finally:
                self.backend = None


class DefaultPerceptor:
    def __init__(
        self,
        settings: Settings,
        *,
        object_factory: Callable[[], Detector[ObjectsResult]] | None = None,
        appearance: AppearanceEmbedder | None = None,
    ) -> None:
        self._pool = ThreadPoolExecutor(3, thread_name_prefix="perception")
        self._pose = _Branch[list[PersonPose]]("pose", lambda: MediaPipePoseBackend(settings))
        self._face = _Branch[Faces]("face", lambda: MediaPipeFaceBackend(settings))
        self._objects = _Branch[ObjectsResult]("objects", object_factory or self._object_detector)
        self._settings = settings
        self._tracker = (
            PeopleTracker(
                settings.max_tracked_people,
                worker=AppearanceWorker(appearance if appearance is not None else HistogramEmbedder()),
            )
            if settings.people_tracking_enabled
            else None
        )
        self._episodes = PhoneEpisodes()
        self._events: list[TrackingEvent] = []
        self._last_frame: Frame | None = None
        self._gaze_person: int | None = None
        self._primary_track_id: int | None = None
        self._regional_person: int | None = None
        self._handheld_sources: dict[ObjectClass, tuple[float, set[int]]] = {}
        self._gaze = GazeEstimator(settings)
        self._confidence = settings.object_confidence

    def _object_detector(self) -> YoloObjectDetector:
        if self._tracker is None:
            return YoloObjectDetector(self._settings)
        return YoloObjectDetector(self._settings, tracker=TRACKER)

    def bind_tracking(self, session_id: UUID) -> None:
        if self._tracker is not None:
            self._tracker.session_id = self._episodes.session_id = session_id

    def take_tracking_events(self) -> list[TrackingEvent]:
        events, self._events = self._events, []
        return events

    def finish_tracking(self) -> list[TrackingEvent]:
        events = self.take_tracking_events()
        events.extend(self._episodes.finish(self._last_frame))
        self._last_frame = None
        return events

    @property
    def failures(self) -> dict[str, int]:
        return {b.name: b.failures for b in (self._pose, self._face, self._objects)}

    def _detect_pose(self, frame: Frame) -> PoseResult:
        persons = self._pose.infer(frame)
        return PoseResult(frame.sequence, persons, compute_pose_features(persons[0]) if persons else None)

    def _detect_face(
        self, frame: Frame, pose_job: Future[tuple[PoseResult, float]]
    ) -> tuple[GazeResult, float]:
        # Only the association step needs the pose. Exclude time waiting for it from face latency.
        wait_ms = 0.0

        def estimate() -> GazeResult:
            nonlocal wait_ms
            faces = self._face.infer(frame)
            start = perf_counter()
            persons = pose_job.result()[0].persons
            wait_ms = (perf_counter() - start) * 1000
            return self._gaze.update(faces, frame.sequence, persons[0] if persons else None)

        failures = self._face.failures
        gaze, elapsed = self._face.run(estimate, GazeResult(frame.sequence, False))
        if self._face.failures != failures:
            self._gaze.mark_absent()
        return gaze, elapsed - wait_ms

    def process(self, frame: Frame) -> FusedFeatures:
        if self._tracker is not None:
            return self._process_tracked(frame)
        start = perf_counter()
        pose_job = self._pool.submit(
            self._pose.run, lambda: self._detect_pose(frame), PoseResult(frame.sequence, [], None)
        )
        face_job = self._pool.submit(self._detect_face, frame, pose_job)
        object_job = self._pool.submit(
            self._objects.run, lambda: self._objects.infer(frame), ObjectsResult(frame.sequence, [], [], 0)
        )
        pose, pose_ms = pose_job.result()
        gaze, face_ms = face_job.result()
        objects, obj_ms = object_job.result()
        before_fusion = perf_counter()
        result = fuse(pose, gaze, objects, frame, confidence=self._confidence)
        end = perf_counter()
        result.latency_ms = {
            "pose": pose_ms,
            "face": face_ms,
            "objects": obj_ms,
            "fusion": (end - before_fusion) * 1000,
            "total": (end - start) * 1000,
        }
        return result

    def _process_tracked(self, frame: Frame) -> FusedFeatures:
        start = perf_counter()
        pose_job = self._pool.submit(self._pose.run, lambda: self._pose.infer(frame), [])
        face_job = self._pool.submit(
            self._face.run,
            lambda: self._face.infer(frame),
            Faces(frame.timestamp, frame.width, frame.height, []),
        )
        object_job = self._pool.submit(
            self._objects.run, lambda: self._objects.infer(frame), ObjectsResult(frame.sequence, [], [], 0)
        )
        poses, pose_ms = pose_job.result()
        faces, face_ms = face_job.result()
        objects, objects_ms = object_job.result()
        result = self.process_detections(frame, poses, faces, objects)
        result.latency_ms.update(
            pose=pose_ms, face=face_ms, objects=objects_ms, total=(perf_counter() - start) * 1000
        )
        return result

    def process_detections(
        self,
        frame: Frame,
        poses: list[PersonPose],
        faces: Faces,
        objects: ObjectsResult,
        *,
        appearance: Mapping[BBox, FloatArray] | None = None,
    ) -> FusedFeatures:
        tracker = self._tracker
        if tracker is None:
            raise RuntimeError("Tracked detections require people tracking")
        association_start = perf_counter()
        boxes = [face.bbox for face in faces.faces]
        candidates = observations(
            objects.persons,
            poses,
            boxes,
            self._settings.max_tracked_people,
            preferred_track_id=self._primary_track_id,
        )
        people = tracker.update(frame, candidates, cached_appearance=appearance)
        face_by_box = {item.bbox: item.face_index for item in candidates}
        primary = next((person for person in people if person.is_primary), None)
        provisional = tracker.primary_candidate(people, candidates)
        subject = primary if primary is not None else provisional
        self._primary_track_id = subject.track_id if subject is not None else None
        fallback = tracker.primary_id is None and not people
        pose_index = subject.pose_index if subject is not None else None
        pose = self._primary_pose(frame, poses, people, pose_index, fallback)
        primary_face = face_by_box.get(subject.bbox) if subject is not None else None
        if tracker.primary_id != self._gaze_person:
            self._gaze = GazeEstimator(self._settings)
            self._gaze_person = tracker.primary_id
        selected = faces.faces if fallback else ([] if primary_face is None else [faces.faces[primary_face]])
        gaze = self._gaze.update(
            replace(faces, faces=selected),
            frame.sequence,
            pose.persons[0] if pose.persons and (fallback or pose_index is not None) else None,
        )
        gaze.face_count, gaze.face_boxes = len(boxes), boxes
        owners = handheld_owners(people, objects.detections, self._confidence, poses=pose.persons)
        primary_objects = {index for index, owner in owners.items() if primary and owner == primary.person_id}
        regional_labels = self._regional_labels(frame.timestamp, people, objects, primary, owners)
        unambiguous = provisional is not None and len(candidates) == 1
        if provisional is not None and not unambiguous:
            primary_objects = {
                index
                for index, item in enumerate(objects.detections)
                if index not in owners
                and fraction_inside(item.bbox, provisional.bbox) >= PhoneThresholds.min_overlap
            }
        association_done = perf_counter()
        result = fuse(
            pose,
            gaze,
            objects,
            frame,
            confidence=self._confidence,
            primary_visible=None if fallback else subject is not None,
            primary_objects=None if fallback or unambiguous else primary_objects,
            regional_labels=None if fallback or unambiguous else regional_labels,
        )
        before_episodes = perf_counter()
        result.people = people
        result.signals.subject_mismatch = tracker.mismatch
        self._track_phones(frame, result, faces, face_by_box, owners)
        self._events = [*tracker.events, *self._events]
        self._last_frame = frame
        end = perf_counter()
        result.latency_ms = {
            "tracking": (association_done - association_start + end - before_episodes) * 1000,
            "fusion": (before_episodes - association_done) * 1000,
        }
        return result

    @staticmethod
    def _primary_pose(
        frame: Frame,
        poses: list[PersonPose],
        people: list[TrackedPerson],
        index: int | None,
        fallback: bool,
    ) -> PoseResult:
        if index is not None and index != 0:
            poses = poses.copy()
            poses[0], poses[index] = poses[index], poses[0]
            for person in people:
                if person.pose_index == 0:
                    person.pose_index = index
                elif person.pose_index == index:
                    person.pose_index = 0
        features = compute_pose_features(poses[0]) if poses and (index is not None or fallback) else None
        return PoseResult(frame.sequence, poses, features)

    def _regional_labels(
        self,
        timestamp: float,
        people: list[TrackedPerson],
        objects: ObjectsResult,
        primary: TrackedPerson | None,
        owners: dict[int, int],
    ) -> set[ObjectClass]:
        # A2 runs the region stage on the largest box and holds class scores across frames.
        largest = max(objects.persons, key=lambda person: person.bbox.area, default=None)
        target = next((person for person in people if largest and person.bbox == largest.bbox), None)
        current = target.person_id if target else None
        previous = self._regional_person
        self._regional_person = current
        labels = set(ObjectClass) - HANDHELDS
        sources: dict[ObjectClass, set[int]] = {}
        for index, owner in owners.items():
            sources.setdefault(objects.detections[index].label, set()).add(owner)
        self._handheld_sources.update({label: (timestamp, ids) for label, ids in sources.items()})
        if primary and primary.person_id == current and previous in (None, current):
            for label in HANDHELDS:
                seen_at, ids = self._handheld_sources.get(label, (float("-inf"), set()))
                if timestamp - seen_at > EvidenceHold.seconds or ids == {primary.person_id}:
                    labels.add(label)
        return labels

    def _track_phones(
        self,
        frame: Frame,
        result: FusedFeatures,
        faces: Faces,
        face_by_box: dict[BBox, int | None],
        owners: dict[int, int],
    ) -> None:
        boxes: dict[int, ObjectDetection] = {}
        for index, owner in owners.items():
            item = result.objects.detections[index]
            if item.label == ObjectClass.PHONE and (
                owner not in boxes or item.confidence > boxes[owner].confidence
            ):
                boxes[owner] = item
        evidence: dict[int, PhoneInteraction] = {}
        for person in result.people:
            phone = boxes.get(person.person_id)
            if phone is None and not (person.is_primary and result.signals.phone_visible):
                continue
            pose = result.pose.persons[person.pose_index] if person.pose_index is not None else None
            face_index = face_by_box.get(person.bbox)
            face = faces.faces[face_index] if face_index is not None else None
            yaw, pitch = result.gaze.yaw_deg, result.gaze.pitch_deg
            if not person.is_primary:
                yaw, pitch = head_angles(face.matrix)[:2] if face and pose else (None, None)
            person.phone = interaction(
                person,
                phone.bbox if phone is not None else None,
                pose,
                face.bbox if face else None,
                yaw,
                pitch,
            )
            evidence[person.person_id] = person.phone
            if person.is_primary:
                result.signals.phone_interaction = person.phone.value
        self._events = list(self._episodes.update(frame, evidence))

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        if self._tracker is not None:
            self._tracker.close()
        self._episodes.finish(None)
        self._last_frame = None
        self._events.clear()
        for branch in (self._pose, self._face, self._objects):
            branch.close()


def build_perceptor(settings: Settings) -> Perceptor:
    return DefaultPerceptor(settings)
