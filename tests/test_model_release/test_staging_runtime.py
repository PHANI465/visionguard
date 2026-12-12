"""The server's gesture selection boundary under staging release control (VG-03).

Fixture-backed: ``install_native_stand_ins`` replaces the native MediaPipe and YOLO models
(not available in CI). The hand backend, the bound gesture model, ``DefaultPerceptor``,
``PipelineManager.start`` with its default perceptor factory and ``SessionRunner`` are the
production code paths an API session goes through.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from backend.config import Settings
from backend.core.events import VGEvent
from backend.core.rules import RuleProfile
from backend.core.types import SourceType
from backend.hands.backend import MediaPipeHandBackend
from backend.hands.learned import GestureModel, GesturePrediction
from backend.model_release import staging
from backend.model_release.fixture_models import centroid_model
from backend.model_release.runtime import StagedPerceptor, build_staged_perceptor
from backend.model_release.state import Load, ReleaseNotReadyError, ReleaseState
from backend.model_release.store import write_gesture_npz
from backend.perception.perceptor import DefaultPerceptor
from backend.pipeline import manager as manager_module
from backend.pipeline.manager import PipelineManager
from tests.test_model_release.staging_helpers import (
    BASE,
    NS,
    PASS,
    Frames,
    NativeStandIns,
    Staging,
    expected,
    frame,
    install_native_stand_ins,
    make_staging,
    remove,
)

PROFILE = RuleProfile(name="release_test", rules=[])


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> NativeStandIns:
    return install_native_stand_ins(monkeypatch)


class Recorded:
    def __init__(self) -> None:
        self.events: list[VGEvent] = []

    def emit(self, event: VGEvent) -> None:
        self.events.append(event)


def settings_for(tmp_path: Path, root: Path | None, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "release_staging_dir": root,
        "models_dir": tmp_path / "models",
        "people_tracking_enabled": False,
        "framing_gate_enabled": False,
        "audio_enabled": False,
    }
    return Settings(**(base | overrides))


def observation(prediction: GesturePrediction) -> dict[str, Any]:
    return {
        "class": prediction.name,
        "confidence": round(prediction.confidence, 4),
        "gesture": prediction.gesture.value,
    }


def run_session(manager: PipelineManager, frames: int = 3) -> UUID:
    key = uuid4()
    runner = manager.start(key, SourceType.FILE, "fixture-frames", 5, PROFILE)
    runner.join(30)
    assert not runner.is_alive()
    assert runner.error is None
    assert runner.stats.frames == frames
    return key


def load_of(env: Staging, key: UUID) -> Load:
    return next(load for load in env.state.loads() if load.session_id == str(key))


def test_new_sessions_load_the_active_release_on_both_sides_of_rollback(
    native: NativeStandIns, tmp_path: Path
) -> None:
    env = make_staging(tmp_path / "staging")
    base_out, pass_out = expected(env.model(BASE)), expected(env.model(PASS))
    # Same hand, same decision (the pass candidate only sharpens the softmax), so the observed
    # confidence is what tells the two releases apart.
    assert base_out.gesture == pass_out.gesture
    assert round(base_out.confidence, 4) != round(pass_out.confidence, 4)
    manager = PipelineManager(
        settings_for(tmp_path, env.root), Recorded(), None, source_factory=lambda *_: Frames(3)
    )
    assert manager.perceptor_factory is manager_module.build_perceptor  # the default, as in the API
    try:
        before = run_session(manager)
        staging.activate(env.root, NS, PASS, env.passing, 1, "act-1")
        during = run_session(manager)
        staging.rollback(env.root, NS, 2, "rb-1")
        after = run_session(manager)
    finally:
        manager.shutdown()
    loads = [load_of(env, key) for key in (before, during, after)]
    assert [(x.ref, x.generation, x.status) for x in loads] == [
        (BASE, 1, "loaded"),
        (PASS, 2, "loaded"),
        (BASE, 3, "loaded"),
    ]
    assert [x.observed for x in loads] == [
        observation(base_out),
        observation(pass_out),
        observation(base_out),
    ]
    for load in loads:
        manifest = env.store.manifest(str(load.ref))
        assert (load.manifest_sha256, load.artifact_sha256) == (manifest.digest, manifest.artifact.sha256)
    assert len(native.landmarkers) == 3  # one native landmarker per session, loaded lazily


def test_the_release_is_bound_at_construction_not_at_the_first_frame(
    native: NativeStandIns, tmp_path: Path
) -> None:
    env = make_staging(tmp_path / "staging")
    staging.activate(env.root, NS, PASS, env.passing, 1, "act-1")
    pass_out = expected(env.model(PASS))
    settings = settings_for(tmp_path, env.root)
    perceptor = manager_module.build_perceptor(settings)
    assert isinstance(perceptor, StagedPerceptor)
    try:
        assert native.landmarkers == []  # the native landmarker still waits for the first frame
        staging.rollback(env.root, NS, 2, "rb-1")  # the pointer moves before that frame ...
        remove(env.artifact(PASS))  # ... and the bound artifact disappears from the store
        perceptor.process(frame(0))
        assert len(native.landmarkers) == 1
        load = env.state.load(perceptor.release.load_id)
        assert (load.ref, load.generation, load.observed) == (PASS, 2, observation(pass_out))
        # A session that was already running keeps its release after the rollback.
        perceptor.process(frame(1))
        assert perceptor.gestures.calls == 2
        assert perceptor.gestures.last == pass_out
        fresh = build_staged_perceptor(settings)
        try:
            assert (fresh.release.ref, fresh.release.generation) == (BASE, 3)
        finally:
            fresh.close()
    finally:
        perceptor.close()


def test_branch_recovery_rebuilds_with_the_bound_release(native: NativeStandIns, tmp_path: Path) -> None:
    env = make_staging(tmp_path / "staging")
    staging.activate(env.root, NS, PASS, env.passing, 1, "act-1")
    pass_out = expected(env.model(PASS))
    perceptor = build_staged_perceptor(settings_for(tmp_path, env.root))
    try:
        staging.rollback(env.root, NS, 2, "rb-1")
        native.failing = True
        for i in range(10):  # RecoveryLimits: ten consecutive failures close the hands backend
            perceptor.process(frame(i))
        assert perceptor.failures["hands"] == 10
        assert native.landmarkers[0].closed
        native.failing = False
        perceptor.process(frame(10))  # the branch calls its factory again
        assert len(native.landmarkers) == 2
        assert perceptor.gestures.last == pass_out
        assert env.state.load(perceptor.release.load_id).observed == observation(pass_out)
    finally:
        perceptor.close()


def test_a_session_that_cannot_bind_its_release_does_not_start(
    native: NativeStandIns, tmp_path: Path
) -> None:
    source = Frames(3)
    manager = PipelineManager(
        settings_for(tmp_path, tmp_path / "missing"), Recorded(), None, source_factory=lambda *_: source
    )
    with pytest.raises(ReleaseNotReadyError, match="no staging state in missing"):
        manager.start(uuid4(), SourceType.FILE, "fixture-frames", 5, PROFILE)
    assert source.closed
    assert manager.active_ids() == []

    env = make_staging(tmp_path / "staging")
    artifact = env.artifact(BASE)
    artifact.chmod(0o644)
    artifact.write_bytes(b"\0" * artifact.stat().st_size)
    source = Frames(3)
    manager = PipelineManager(
        settings_for(tmp_path, env.root), Recorded(), None, source_factory=lambda *_: source
    )
    with pytest.raises(ReleaseNotReadyError, match="do not match their digest"):
        manager.start(uuid4(), SourceType.FILE, "fixture-frames", 5, PROFILE)
    assert source.closed
    assert manager.active_ids() == []
    assert env.state.loads()[-1].status == "failed"
    assert native.landmarkers == []  # nothing ran: no fallback to the rules or another model
    for flag in ("hands_enabled", "hand_gesture_model"):
        with pytest.raises(ReleaseNotReadyError, match="needs HANDS_ENABLED and HAND_GESTURE_MODEL"):
            build_staged_perceptor(settings_for(tmp_path, env.root, **{flag: False}))
    with pytest.raises(ReleaseNotReadyError, match="RELEASE_STAGING_DIR is not set"):
        build_staged_perceptor(settings_for(tmp_path, None))


def test_audit_write_failures_do_not_stop_the_session(
    native: NativeStandIns, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make_staging(tmp_path / "staging")

    def locked(*_args: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    perceptor = build_staged_perceptor(settings_for(tmp_path, env.root))
    try:
        monkeypatch.setattr(ReleaseState, "record_observation", locked)
        monkeypatch.setattr(ReleaseState, "attach_session", locked)
        perceptor.bind_tracking(uuid4())
        perceptor.process(frame(0))
        assert perceptor.gestures.last == expected(env.model(BASE))
    finally:
        perceptor.close()


def test_without_release_control_the_default_selection_is_unchanged(
    native: NativeStandIns, tmp_path: Path
) -> None:
    settings = settings_for(tmp_path, None)
    perceptor = manager_module.build_perceptor(settings)
    try:
        assert type(perceptor) is DefaultPerceptor
    finally:
        perceptor.close()
    models = settings.models_dir
    assert MediaPipeHandBackend(settings)._gestures is None  # no hand_gestures.npz: the rules
    models.mkdir(parents=True)
    write_gesture_npz(centroid_model(), models / "hand_gestures.npz")
    backend = MediaPipeHandBackend(settings)
    assert isinstance(backend._gestures, GestureModel)
    (hand,) = backend.detect(frame(0))
    assert hand.gesture == expected(GestureModel.load(models / "hand_gestures.npz")).gesture
    off = settings.model_copy(update={"hand_gesture_model": False})
    assert MediaPipeHandBackend(off)._gestures is None
