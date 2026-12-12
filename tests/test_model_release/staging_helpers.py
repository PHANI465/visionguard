"""Shared set-up for the VG-03 staging tests.

* ``make_staging``: a disposable staging directory with the VG-02 fixture models registered
  in its own store, stored gate evidence for the passing and the degraded candidate, and
  (by default) the fixture baseline bootstrapped.
* ``install_native_stand_ins``: replaces only the **native** models, which CI does not
  download: the MediaPipe hand landmarker (``hand_landmarker.task``) answers every frame with
  one authored fixture hand, and the pose, face and object backends see nobody. The hand
  backend, the gesture model, the perceptor, the pipeline manager and the session runner are
  the real ones, so a test through them exercises the server's selection boundary. Evidence
  made this way is fixture-backed; ``probe-session`` runs the real landmarker.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from mediapipe.tasks.python import vision

from backend.core.testing import make_frame
from backend.core.types import Frame, ObjectsResult, SourceType
from backend.gaze.face import Faces
from backend.hands.learned import GestureModel, GesturePrediction
from backend.model_release import staging
from backend.model_release.cohort import load_fixture
from backend.model_release.evaluate import evaluate_pair
from backend.model_release.fixture_models import install_fixture_models
from backend.model_release.gate import decide, load_policy
from backend.model_release.spec import load_spec
from backend.model_release.state import ReleaseState
from backend.model_release.store import ReleaseStore
from backend.perception import perceptor as perceptor_module

NS = "fixture-staging"
BASE, PASS, DEGRADED = (
    f"gesture-fixture@{v}" for v in ("baseline-1", "candidate-pass-1", "candidate-degraded-1")
)
WIDTH, HEIGHT = 640, 480  # 4:3, the aspect of the fixture case below
FIXTURE = load_fixture()
# Not saturated for the fixture models: baseline-1 says "four" 0.8696, candidate-pass-1 0.9148.
HAND = FIXTURE.case_ids.index("fx1-palm_thumb_in-right-r+0-4x3")


@dataclass(frozen=True)
class Staging:
    root: Path
    passing: Path  # evaluate result: candidate-pass-1 vs baseline-1, pass, authorizes fixture-staging
    failing: Path  # evaluate result: candidate-degraded-1 vs baseline-1, fail

    @property
    def state(self) -> ReleaseState:
        return ReleaseState.open(self.root)

    @property
    def store(self) -> ReleaseStore:
        return ReleaseStore(self.root / "releases")

    def artifact(self, ref: str) -> Path:
        return self.store.artifact_path(self.store.manifest(ref).artifact.sha256)

    def model(self, ref: str) -> GestureModel:
        return staging.verify_release(self.store, ref, load_spec(), NS)[1]


def write_evidence(store: ReleaseStore, candidate: str, path: Path) -> Path:
    """What ``model_release.py evaluate --mode fixture --out`` writes."""
    spec, policy = load_spec(), load_policy()
    report = evaluate_pair(store, spec, policy, FIXTURE, store.manifest(BASE), store.manifest(candidate))
    decision = decide(report, policy, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"report": report.model_dump(mode="json"), "decision": decision.model_dump(mode="json")}
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def make_staging(root: Path, *, bootstrap: bool = True) -> Staging:
    store = ReleaseStore(root / "releases")
    install_fixture_models(store, load_spec(), root / "work")
    passing = write_evidence(store, PASS, root / "evidence" / "pass.json")
    failing = write_evidence(store, DEGRADED, root / "evidence" / "degraded.json")
    if bootstrap:
        staging.bootstrap(root, NS, BASE, "boot-1")
    return Staging(root, passing, failing)


def remove(path: Path) -> None:
    path.chmod(0o644)  # the store writes artifacts read-only
    path.unlink()


# --- native model stand-ins ----------------------------------------------------------------


def _landmarks(points: np.ndarray) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]) if len(p) > 2 else 0.0) for p in points
    ]


@dataclass
class FixtureLandmarker:
    """Answers like ``vision.HandLandmarker.detect_for_video`` with one authored hand."""

    case: int = HAND
    failing: bool = False
    calls: int = 0
    closed: bool = False

    def detect_for_video(self, image: object, timestamp_ms: int) -> SimpleNamespace:
        self.calls += 1
        if self.failing:
            raise RuntimeError("native hand landmarker failed")
        return SimpleNamespace(
            hand_landmarks=[_landmarks(FIXTURE.points[self.case])],
            hand_world_landmarks=[_landmarks(FIXTURE.world[self.case])] if FIXTURE.world is not None else [],
            handedness=[[SimpleNamespace(category_name="Right", score=0.98)]],
        )

    def close(self) -> None:
        self.closed = True


class _Nobody:
    def __init__(self, empty: str) -> None:
        self.empty = empty

    def detect(self, frame: Frame) -> object:
        if self.empty == "faces":
            return Faces(frame.timestamp, frame.width, frame.height, [])
        if self.empty == "objects":
            return ObjectsResult(frame.sequence, [], [], 0)
        return []

    def close(self) -> None:
        return None


@dataclass
class NativeStandIns:
    landmarkers: list[FixtureLandmarker] = field(default_factory=list)
    failing: bool = False
    case: int = HAND  # the fixture hand every new stand-in landmarker answers with


def install_native_stand_ins(monkeypatch: pytest.MonkeyPatch) -> NativeStandIns:
    stand_ins = NativeStandIns()

    def create(options: object) -> FixtureLandmarker:
        landmarker = FixtureLandmarker(case=stand_ins.case, failing=stand_ins.failing)
        stand_ins.landmarkers.append(landmarker)
        return landmarker

    monkeypatch.setattr(vision.HandLandmarker, "create_from_options", create)
    monkeypatch.setattr(perceptor_module, "MediaPipePoseBackend", lambda _s: _Nobody("poses"))
    monkeypatch.setattr(perceptor_module, "MediaPipeFaceBackend", lambda _s: _Nobody("faces"))
    monkeypatch.setattr(perceptor_module, "YoloObjectDetector", lambda *_a, **_k: _Nobody("objects"))
    return stand_ins


def frame(i: int) -> Frame:
    return make_frame(sequence=i, timestamp=1_700_000_000.0 + i / 5, width=WIDTH, height=HEIGHT)


def expected(model: GestureModel, case: int = HAND) -> GesturePrediction:
    """What the hand backend's call gives for the stand-in hand: same landmarks, same aspect."""
    points = np.zeros((21, 3), dtype=np.float32)
    points[:, :2] = FIXTURE.points[case]
    return model.predict(points, WIDTH / HEIGHT)


def write_video(path: Path, frames: int = 10, fps: float = 10.0) -> Path:
    """A small 4:3 video for the real file source (the stand-in landmarker supplies the hand)."""
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), (i * 20) % 255, dtype=np.uint8))
    writer.release()
    return path


class Frames:
    """A finite file-like source of blank frames (the stand-in landmarker supplies the hand)."""

    source_id = "fixture-frames"
    source_type = SourceType.FILE
    is_live = False
    frames_dropped = 0

    def __init__(self, count: int) -> None:
        self.left = count
        self.sent = 0
        self.closed = False
        self.exhausted = False

    def open(self) -> None:
        return None

    def read(self, timeout_s: float = 1.0) -> Frame | None:
        if self.left == 0:
            self.exhausted = True
            return None
        self.left -= 1
        self.sent += 1
        return frame(self.sent - 1)

    def close(self) -> None:
        self.closed = True
