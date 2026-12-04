from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from typing import Generic, Protocol, TypeVar

import structlog

from backend.config import Settings
from backend.core.protocols import Perceptor
from backend.core.types import Frame, FusedFeatures, GazeResult, ObjectsResult, PersonPose, PoseResult
from backend.gaze.estimator import GazeEstimator
from backend.gaze.face import Faces, MediaPipeFaceBackend
from backend.objects.detector import YoloObjectDetector
from backend.perception.fusion import fuse
from backend.pose.backend import MediaPipePoseBackend
from backend.pose.features import compute_pose_features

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
        self, settings: Settings, *, object_factory: Callable[[], Detector[ObjectsResult]] | None = None
    ) -> None:
        self._pool = ThreadPoolExecutor(3, thread_name_prefix="perception")
        self._pose = _Branch[list[PersonPose]]("pose", lambda: MediaPipePoseBackend(settings))
        self._face = _Branch[Faces]("face", lambda: MediaPipeFaceBackend(settings))
        self._objects = _Branch[ObjectsResult](
            "objects", object_factory or (lambda: YoloObjectDetector(settings))
        )
        self._gaze = GazeEstimator(settings)
        self._confidence = settings.object_confidence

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

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for branch in (self._pose, self._face, self._objects):
            branch.close()


def build_perceptor(settings: Settings) -> Perceptor:
    return DefaultPerceptor(settings)
