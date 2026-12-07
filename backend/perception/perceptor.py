from collections.abc import Callable, Hashable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable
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
    HandObservation,
    ObjectClass,
    ObjectDetection,
    ObjectsResult,
    PersonPose,
    PhoneInteraction,
    PoseResult,
    Posture,
    PresenceState,
    TrackedPerson,
)
from backend.gaze.estimator import GazeEstimator, head_angles
from backend.gaze.face import Faces, MediaPipeFaceBackend
from backend.hands.backend import MediaPipeHandBackend
from backend.objects.detector import YoloObjectDetector
from backend.objects.region import HandheldHistory, RegionObjects, RegionSettings, RegionTarget
from backend.perception.fusion import fuse, plausible_observations
from backend.perception.glances import GlanceCounter
from backend.perception.hands import (
    HandSignals,
    assign_hands,
    raised_open_hands,
    real_hands,
    veto_phones,
)
from backend.perception.standing import StandingDetector
from backend.pose.backend import MediaPipePoseBackend
from backend.pose.features import compute_pose_features
from backend.tracking.appearance import AppearanceEmbedder, AppearanceWorker, HistogramEmbedder
from backend.tracking.association import fraction_inside, observations
from backend.tracking.people import PeopleTracker
from backend.tracking.phone import (
    PhoneEpisodes,
    PhoneThresholds,
    Speakerphone,
    handheld_owners,
    interaction,
)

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


@runtime_checkable
class OwnedDetector(Protocol):
    def detect_owned(self, frame: Frame, previous: RegionTarget | None) -> RegionObjects: ...
    def score_region(self, frame: Frame, target: RegionTarget) -> dict[ObjectClass, float]: ...


class _Branch(Generic[U]):
    def __init__(self, name: str, factory: Callable[[], Detector[U]]) -> None:
        self.name = name
        self.factory = factory
        self.backend: Detector[U] | None = None
        self.failures = self.consecutive = 0

    def get(self) -> Detector[U]:
        if self.backend is None:
            self.backend = self.factory()
        return self.backend

    def infer(self, frame: Frame) -> U:
        return self.get().detect(frame)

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
        self._pool = ThreadPoolExecutor(4, thread_name_prefix="perception")
        self._pose = _Branch[list[PersonPose]]("pose", lambda: MediaPipePoseBackend(settings))
        self._face = _Branch[Faces]("face", lambda: MediaPipeFaceBackend(settings))
        self._hands = (
            _Branch[list[HandObservation]]("hands", lambda: MediaPipeHandBackend(settings))
            if settings.hands_enabled
            else None
        )
        self._hand_signals = HandSignals()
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
        self._speakerphone = Speakerphone()
        self._glances = GlanceCounter()
        self._standing = StandingDetector()
        self._events: list[TrackingEvent] = []
        self._last_frame: Frame | None = None
        self._gaze_person: int | None = None
        self._primary_track_id: int | None = None
        self._region_target: RegionTarget | None = None
        self._history = HandheldHistory()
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
        return {b.name: b.failures for b in self._branches}

    @property
    def _branches(self) -> list[_Branch[Any]]:
        branches: list[_Branch[Any]] = [self._pose, self._face, self._objects]
        return branches if self._hands is None else [*branches, self._hands]

    def _submit_hands(self, frame: Frame) -> Future[tuple[list[HandObservation], float]] | None:
        hands = self._hands
        if hands is None:
            return None
        return self._pool.submit(hands.run, lambda: hands.infer(frame), [])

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
        hand_job = self._submit_hands(frame)
        pose, pose_ms = pose_job.result()
        gaze, face_ms = face_job.result()
        objects, obj_ms = object_job.result()
        hands, hands_ms = hand_job.result() if hand_job is not None else ([], 0.0)
        before_fusion = perf_counter()
        subject = pose.persons[0] if pose.persons else None
        hands = real_hands(hands, gaze.face_boxes or ([gaze.face_bbox] if gaze.face_bbox else []))
        assign_hands(hands, subject, None, frame.width / frame.height)
        objects = veto_phones(objects, hands)
        if isinstance(objects, RegionObjects) and raised_open_hands(hands, subject):
            objects = replace(
                objects,
                visible_scores={k: v for k, v in objects.visible_scores.items() if k != ObjectClass.PHONE},
            )
        result = fuse(pose, gaze, objects, frame, confidence=self._confidence)
        self._hand_signals.update(result, hands, subject)
        result.signals.down_glances = self._glances.update(result)
        end = perf_counter()
        result.latency_ms = {
            "pose": pose_ms,
            "face": face_ms,
            "objects": obj_ms,
            "fusion": (end - before_fusion) * 1000,
            "total": (end - start) * 1000,
        }
        if hand_job is not None:
            result.latency_ms["hands"] = hands_ms
        return result

    def _owned_backend(self) -> OwnedDetector | None:
        backend = self._objects.backend
        if hasattr(type(backend), "detect_owned") and isinstance(backend, OwnedDetector):
            return backend
        return None

    def _detect_tracked_objects(self, frame: Frame) -> ObjectsResult:
        detector = self._objects.get()
        owned = self._owned_backend()
        return owned.detect_owned(frame, self._region_target) if owned else detector.detect(frame)

    def _process_tracked(self, frame: Frame) -> FusedFeatures:
        start = perf_counter()
        pose_job = self._pool.submit(self._pose.run, lambda: self._pose.infer(frame), [])
        face_job = self._pool.submit(
            self._face.run,
            lambda: self._face.infer(frame),
            Faces(frame.timestamp, frame.width, frame.height, []),
        )
        object_job = self._pool.submit(
            self._objects.run,
            lambda: self._detect_tracked_objects(frame),
            ObjectsResult(frame.sequence, [], [], 0),
        )
        hand_job = self._submit_hands(frame)
        poses, pose_ms = pose_job.result()
        faces, face_ms = face_job.result()
        objects, objects_ms = object_job.result()
        hands, hands_ms = hand_job.result() if hand_job is not None else ([], 0.0)
        result = self.process_detections(frame, poses, faces, objects, hands=hands)
        result.latency_ms.update(
            pose=pose_ms, face=face_ms, objects=objects_ms, total=(perf_counter() - start) * 1000
        )
        if hand_job is not None:
            result.latency_ms["hands"] = hands_ms
        return result

    def process_detections(
        self,
        frame: Frame,
        poses: list[PersonPose],
        faces: Faces,
        objects: ObjectsResult,
        *,
        appearance: Mapping[BBox, FloatArray] | None = None,
        regions: Mapping[BBox, dict[ObjectClass, float]] | None = None,
        hands: list[HandObservation] | None = None,
    ) -> FusedFeatures:
        tracker = self._tracker
        if tracker is None:
            raise RuntimeError("Tracked detections require people tracking")
        association_start = perf_counter()
        hands = real_hands(hands or [], [face.bbox for face in faces.faces])
        objects = veto_phones(objects, hands)
        boxes = [face.bbox for face in faces.faces]
        candidates = plausible_observations(
            observations(
                objects.persons,
                poses,
                boxes,
                self._settings.max_tracked_people,
                preferred_track_id=self._primary_track_id,
            ),
            objects.persons,
            poses,
        )
        people = tracker.update(frame, candidates, cached_appearance=appearance)
        face_by_box = {item.bbox: item.face_index for item in candidates}
        primary = next((person for person in people if person.is_primary), None)
        provisional = tracker.primary_candidate(people, candidates)
        subject = primary if primary is not None else provisional
        self._primary_track_id = subject.track_id if subject is not None else None
        fallback = subject is None and tracker.primary_id is None
        pose_index = subject.pose_index if subject is not None else None
        pose = self._primary_pose(frame, poses, people, pose_index, fallback)
        subject_pose = pose.persons[0] if pose.persons and (fallback or pose_index is not None) else None
        assign_hands(
            hands, subject_pose, subject.bbox if subject is not None else None, frame.width / frame.height
        )
        primary_face = face_by_box.get(subject.bbox) if subject is not None else None
        previous = self._region_target
        promoted = (
            self._gaze_person is None
            and primary is not None
            and previous is not None
            and previous.track_id == primary.track_id
            and previous.bbox.iou(primary.bbox) >= RegionSettings.min_region_iou
        )
        if tracker.primary_id != self._gaze_person:
            if not promoted:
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
        target = (
            RegionTarget(subject.bbox, subject.track_id, primary.person_id if primary is not None else None)
            if subject is not None
            else None
        )
        single = target is not None and len(candidates) == 1
        if single and primary is not None:
            owners = {
                index: primary.person_id
                for index, item in enumerate(objects.detections)
                if item.label in HANDHELDS and item.confidence >= self._confidence
            }
        primary_objects: set[int] | None = {
            index for index, owner in owners.items() if primary is not None and owner == primary.person_id
        }
        if provisional is not None and not single:
            primary_objects = {
                index
                for index, item in enumerate(objects.detections)
                if index not in owners
                and fraction_inside(item.bbox, provisional.bbox) >= PhoneThresholds.min_overlap
            }
        if single or fallback:
            primary_objects = None
        region = self._subject_region(frame, objects, target, regions)
        if raised_open_hands(hands, subject_pose):
            region.pop(ObjectClass.PHONE, None)
        self._region_target = target
        evidence: dict[Hashable, dict[ObjectClass, float]] = {
            ("person", person.person_id): {} for person in people
        }
        if target is not None:
            if promoted and previous is not None:
                self._history.promote(previous.owner, target.owner)
            evidence[target.owner] = region
        for index, item in enumerate(objects.detections):
            if item.label not in HANDHELDS or item.confidence < self._confidence:
                continue
            owner: Hashable = None
            if index in owners:
                owner = ("person", owners[index])
            elif target is not None and (primary_objects is None or index in primary_objects):
                owner = target.owner
            if owner is not None:
                scores = evidence[owner]
                scores[item.label] = max(scores.get(item.label, 0.0), item.confidence)
        held = self._history.update(frame.timestamp, evidence)
        if target is not None or not fallback:
            visible = held.get(target.owner, {}) if target is not None else {}
            objects = RegionObjects(
                frame.sequence, objects.detections, objects.persons, objects.person_count, visible, target
            )
        association_done = perf_counter()
        result = fuse(
            pose,
            gaze,
            objects,
            frame,
            confidence=self._confidence,
            primary_visible=None if fallback else subject is not None,
            primary_objects=primary_objects,
        )
        before_episodes = perf_counter()
        result.people = people
        result.signals.subject_mismatch = tracker.mismatch
        if primary is not None:
            primary_pose = result.pose.persons[primary.pose_index] if primary.pose_index is not None else None
            seated = primary.state == PresenceState.PRESENT and not primary.standing
            if self._standing.update(frame.timestamp, primary.person_id, primary_pose, seated):
                primary.standing = True
            # Standing up is leaving the seat, even while the box still overlaps it.
            state = PresenceState.AWAY if primary.standing else primary.state
            result.signals.presence = state.value
            if primary.standing:
                result.signals.posture = Posture.STANDING.value
        elif tracker.primary_id is not None:
            result.signals.presence = PresenceState.ABSENT.value
        self._hand_signals.update(result, hands, subject_pose)
        result.signals.down_glances = self._glances.update(result)
        self._track_phones(frame, result, faces, face_by_box, owners, held)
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

    def _subject_region(
        self,
        frame: Frame,
        objects: ObjectsResult,
        target: RegionTarget | None,
        recorded: Mapping[BBox, dict[ObjectClass, float]] | None,
    ) -> dict[ObjectClass, float]:
        if target is None:
            return {}
        previous = self._region_target
        if recorded is not None:
            if len(objects.persons) == 1 and isinstance(objects, RegionObjects):
                return objects.visible_scores.copy()
            if previous is not None and target.bbox.iou(previous.bbox) >= RegionSettings.min_region_iou:
                return recorded.get(previous.bbox, recorded.get(target.bbox, {})).copy()
            return recorded.get(target.bbox, {}).copy()
        if isinstance(objects, RegionObjects):
            origin = objects.region_target
            if origin and origin.bbox == target.bbox and origin.person_id in (None, target.person_id):
                return objects.visible_scores.copy()
            if origin is None:
                largest = max(objects.persons, key=lambda person: person.bbox.area, default=None)
                if largest is not None and largest.bbox == target.bbox:
                    return objects.visible_scores.copy()
        detector = self._owned_backend()
        return detector.score_region(frame, target) if detector is not None else {}

    def _track_phones(
        self,
        frame: Frame,
        result: FusedFeatures,
        faces: Faces,
        face_by_box: dict[BBox, int | None],
        owners: dict[int, int],
        held: Mapping[Hashable, dict[ObjectClass, float]],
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
            if held.get(("person", person.person_id), {}).get(ObjectClass.PHONE, 0.0) < self._confidence:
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
        primary = next((person for person in result.people if person.is_primary), None)
        if primary is not None and self._speakerphone.update(
            frame.timestamp, primary.person_id, result.signals.mar, primary.phone is not None
        ):
            primary.phone = evidence[primary.person_id] = PhoneInteraction.CALLING
        if primary is not None and primary.phone is not None:
            result.signals.phone_interaction = primary.phone.value
        self._events = list(self._episodes.update(frame, evidence))

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        if self._tracker is not None:
            self._tracker.close()
        self._episodes.finish(None)
        self._last_frame = None
        self._events.clear()
        for branch in self._branches:
            branch.close()


def build_perceptor(settings: Settings) -> Perceptor:
    return DefaultPerceptor(settings)
