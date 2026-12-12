"""Opt-in staging selection at the server's gesture boundary (VG-03).

With ``RELEASE_STAGING_DIR`` set, ``backend.pipeline.manager.build_perceptor`` (the
``PipelineManager`` default every API and replay session goes through) calls
``build_staged_perceptor`` instead of the default perceptor. It binds the staging
environment's active release **when the perceptor is constructed**:

1. read the pointer, verify the active artifact and load it (``staging.bind_active``), and
   record the load; any problem raises ``ReleaseNotReadyError`` and the session does not start;
2. hand the loaded model to the hands branch factory. The MediaPipe hand landmarker still
   loads lazily on the first frame, as before, but the gesture model it uses is the one bound
   in step 1: a pointer change, or a replaced or deleted file, before the first frame or
   during a branch recovery cannot change it;
3. record the first prediction the hand backend makes with it (``loads.observed``).

A running session keeps the release it bound until it ends; only sessions started after an
activation or rollback get the new active release. With the setting unset none of this is
imported and the default selection (``models/hand_gestures.npz`` or the rules) is unchanged.

Shadow replay (VG-04) passes a ``ShadowTap``: after each active prediction (or failure) the
tap gets the same landmarks, the active outcome and its monotonic duration, runs the shadow
release and aggregates. The active prediction is returned unchanged and a tap failure is
swallowed, so the session's output is the same with or without it. The API never passes one.
"""

from __future__ import annotations

import sqlite3
from threading import Lock
from time import perf_counter_ns
from uuid import UUID

import structlog

from backend.config import Settings
from backend.core.types import Frame, FusedFeatures, HandObservation
from backend.hands.backend import MediaPipeHandBackend
from backend.hands.learned import GesturePrediction, Points
from backend.model_release.shadow import Predictor, ShadowTap
from backend.model_release.staging import BoundRelease, bind_active
from backend.model_release.state import ReleaseNotReadyError, ReleaseState
from backend.perception.perceptor import DefaultPerceptor, _Branch

log = structlog.get_logger(__name__)


class ObservedGestures:
    """The bound release's model as the hand backend calls it. Records the first prediction
    of the session (class, confidence, gesture) against the load record, and keeps the
    latest one and a call count in memory for diagnostics. ``shadow``, when given, sees every
    call's outcome (see the module docstring). ``model`` is the bound release's model; a
    staging drill may wrap it to inject a fault, never the API."""

    def __init__(self, release: BoundRelease, state: ReleaseState, shadow: ShadowTap | None = None) -> None:
        self.release = release
        self.model: Predictor = release.model
        self.shadow = shadow
        self._state = state
        self._lock = Lock()
        self.calls = 0
        self.last: GesturePrediction | None = None

    def predict(self, landmarks: Points, aspect: float) -> GesturePrediction:
        tap = self.shadow
        if tap is None:
            prediction = self.model.predict(landmarks, aspect)
        else:
            start = perf_counter_ns()
            try:
                prediction = self.model.predict(landmarks, aspect)
            except Exception as exc:  # observed, then re-raised: the hands branch handles it as before
                tap.observe(landmarks, aspect, None, perf_counter_ns() - start, type(exc).__name__)
                raise
            tap.observe(landmarks, aspect, prediction, perf_counter_ns() - start)
        with self._lock:
            self.calls += 1
            first = self.calls == 1
            self.last = prediction
        if first:
            self._record(prediction)
        return prediction

    def _record(self, prediction: GesturePrediction) -> None:
        observed = {
            "class": prediction.name,
            "confidence": round(prediction.confidence, 4),
            "gesture": prediction.gesture.value,
        }
        release = self.release
        log.info(
            "gesture_release_observed",
            ref=release.ref,
            generation=release.generation,
            load_id=release.load_id,
            **observed,
        )
        try:
            self._state.record_observation(release.load_id, observed)
        except sqlite3.Error:
            # The session keeps its predictions; the log line above still names the version.
            log.exception("gesture_release_observation_not_recorded", load_id=release.load_id)


class StagedPerceptor(DefaultPerceptor):
    """The default perceptor with the hands branch bound to one staging release."""

    def __init__(
        self,
        settings: Settings,
        release: BoundRelease,
        state: ReleaseState,
        shadow: ShadowTap | None = None,
    ) -> None:
        gestures = ObservedGestures(release, state, shadow)
        super().__init__(settings)
        # Swap the hands branch's factory before anything is built (a branch builds its backend
        # on first use). Done here, not through a new DefaultPerceptor parameter, because any
        # edit under backend/perception/ changes perception_fingerprint and would mark every
        # cached perception recording stale.
        if self._hands is not None:
            self._hands = _Branch[list[HandObservation]](
                "hands", lambda: MediaPipeHandBackend(settings, gestures=gestures)
            )
        self.release = release
        self.gestures = gestures
        self._state = state

    def process(self, frame: Frame) -> FusedFeatures:
        if self.gestures.shadow is not None:
            self.gestures.shadow.frame_ts = frame.timestamp  # replay frame time, for the windows
        return super().process(frame)

    def bind_tracking(self, session_id: UUID) -> None:
        super().bind_tracking(session_id)
        release = self.release
        log.info(
            "gesture_release_session",
            session_id=str(session_id),
            ref=release.ref,
            generation=release.generation,
            load_id=release.load_id,
        )
        try:
            self._state.attach_session(release.load_id, str(session_id))
        except sqlite3.Error:
            log.exception("gesture_release_session_not_recorded", load_id=release.load_id)


def build_staged_perceptor(settings: Settings, *, shadow: ShadowTap | None = None) -> StagedPerceptor:
    directory = settings.release_staging_dir
    if directory is None:
        raise ReleaseNotReadyError("RELEASE_STAGING_DIR is not set")
    if not (settings.hands_enabled and settings.hand_gesture_model):
        raise ReleaseNotReadyError("staging release control needs HANDS_ENABLED and HAND_GESTURE_MODEL on")
    state, release = bind_active(directory)
    log.info(
        "gesture_release_bound",
        namespace=release.namespace,
        generation=release.generation,
        ref=release.ref,
        manifest_sha256=release.manifest_sha256,
        artifact_sha256=release.artifact_sha256,
        load_id=release.load_id,
    )
    return StagedPerceptor(settings, release, state, shadow)
