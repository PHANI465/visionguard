from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from threading import Event, Thread
from typing import Protocol, runtime_checkable
from uuid import UUID, uuid4

import numpy as np
import structlog

from backend.audio.monitor import AudioMonitor
from backend.config import Settings
from backend.core.events import (
    ActivityEvent,
    AnomalyEvent,
    FramingStatus,
    OverlayEvent,
    PersonEvent,
    PhoneEpisodeEvent,
    PipelineState,
    SessionLifecycleEvent,
    StatusEvent,
    ts_to_dt,
    utcnow,
)
from backend.core.protocols import (
    ActivityClassifier,
    AnomalyScorer,
    EventSink,
    FrameSource,
    Perceptor,
    SnapshotStore,
)
from backend.core.types import (
    ActivityPrediction,
    AnomalyResult,
    Frame,
    FusedFeatures,
    ImageArray,
    SeverityLevel,
    Signals,
    SourceType,
)
from backend.perception.framing import FramingGate, FramingPhase, FramingState, framing_status
from backend.pipeline.recording import SessionRecorder

OverlayBuilder = Callable[[UUID, FusedFeatures, float, SeverityLevel], OverlayEvent]
log = structlog.get_logger()


@runtime_checkable
class TrackingEvents(Protocol):
    def bind_tracking(self, session_id: UUID) -> None: ...
    def take_tracking_events(self) -> list[PersonEvent | PhoneEpisodeEvent]: ...
    def finish_tracking(self) -> list[PersonEvent | PhoneEpisodeEvent]: ...


def build_overlay() -> OverlayBuilder:
    from backend.perception.overlay import to_overlay_event

    builder: OverlayBuilder = to_overlay_event
    return builder


@dataclass(frozen=True)
class RunnerLimits:
    status_period_s: float = 2.0
    browser_idle_s: float = 60.0
    stats_window: int = 50


@dataclass(frozen=True)
class RunnerStats:
    frames: int = 0
    fps: float = 0.0
    last_activity: ActivityPrediction | None = None
    last_anomaly: AnomalyResult | None = None


class SessionRunner(Thread):
    def __init__(
        self,
        session_id: UUID | str,
        source: FrameSource,
        perceptor: Perceptor,
        classifier: ActivityClassifier,
        scorer: AnomalyScorer,
        sink: EventSink,
        snapshots: SnapshotStore | None,
        settings: Settings,
        save_flagged_frames: bool,
        *,
        overlay_builder: OverlayBuilder | None = None,
        source_opened: bool = False,
        recorder: SessionRecorder | None = None,
        framing: FramingGate | None = None,
        audio: AudioMonitor | None = None,
    ) -> None:
        super().__init__(name=f"visionguard-{session_id}", daemon=True)
        self.session_id = UUID(str(session_id))
        self.source = source
        self.perceptor = perceptor
        self._tracking = perceptor if isinstance(perceptor, TrackingEvents) else None
        if self._tracking is not None:
            self._tracking.bind_tracking(self.session_id)
        self.classifier = classifier
        self.scorer = scorer
        self.sink = sink
        self.snapshots = snapshots
        self.settings = settings
        self.save_flagged_frames = save_flagged_frames
        self._overlay = overlay_builder or build_overlay()
        self._opened = source_opened
        self._recorder = recorder
        self._framing = framing
        self._audio = audio
        self._message: str | None = None
        self._framing_status: FramingStatus | None = None
        self._stopping = Event()
        self._window: deque[FusedFeatures] = deque(maxlen=classifier.window_size)
        self._latencies: deque[float] = deque(maxlen=RunnerLimits.stats_window)
        self._times: deque[float] = deque(maxlen=RunnerLimits.stats_window)
        self._latest: tuple[ImageArray, FusedFeatures] | None = None
        self._stats = RunnerStats()
        self._state: PipelineState = "starting"
        self._status_ts: float | None = None
        self._last_frame_ts: float | None = None
        self.error: str | None = None

    @property
    def stats(self) -> RunnerStats:
        return self._stats

    def latest_frame(self) -> tuple[ImageArray, FusedFeatures] | None:
        return self._latest

    def stop(self) -> None:
        self._stopping.set()

    def _timestamp(self) -> datetime:
        return ts_to_dt(self._last_frame_ts) if self._last_frame_ts is not None else utcnow()

    def _status(
        self, state: PipelineState, message: str | None = None, framing: FramingStatus | None = None
    ) -> None:
        anomaly = self.stats.last_anomaly
        p50, p95 = np.percentile(self._latencies, [50, 95]) if self._latencies else (0.0, 0.0)
        self.sink.emit(
            StatusEvent(
                session_id=self.session_id,
                timestamp=self._timestamp(),
                state=state,
                message=message,
                fps=self.stats.fps,
                frames_processed=self.stats.frames,
                frames_dropped=self.source.frames_dropped,
                baseline_progress=anomaly.baseline_progress if anomaly else 0,
                latency_ms_p50=p50,
                latency_ms_p95=p95,
                framing=framing,
            )
        )
        self._state, self._message, self._framing_status = state, message, framing
        self._status_ts = self._times[-1] if self._times else None

    def _emit_anomaly(
        self, frame: Frame, fused: FusedFeatures, result: AnomalyResult, prediction: ActivityPrediction | None
    ) -> None:
        event_id = uuid4()
        path = None
        primary = [fused.gaze.face_bbox] if fused.gaze.face_bbox is not None else []
        boxes = fused.gaze.face_boxes or primary
        # Never save a snapshot with an unblurred bystander: require a box for every detected face.
        can_blur = len(boxes) >= max(fused.gaze.face_count, fused.signals.face_count)
        if (
            self.save_flagged_frames
            and self.snapshots is not None
            and (can_blur or not self.settings.blur_faces_in_snapshots)
        ):
            try:
                path = self.snapshots.save(str(self.session_id), str(event_id), frame.image, boxes)
            except Exception:
                log.exception(
                    "anomaly_snapshot_failed", session_id=str(self.session_id), event_id=str(event_id)
                )
        self.sink.emit(
            AnomalyEvent(
                session_id=self.session_id,
                event_id=event_id,
                timestamp=ts_to_dt(fused.timestamp),
                severity=result.score,
                level=result.level,
                flags=result.flags,
                new_flags=result.new_flags,
                rule_score=result.rule_score,
                deviation_score=result.deviation_score,
                activity_label=prediction.label if prediction else None,
                frame_number=fused.sequence,
                snapshot_path=path,
                snapshot_url=f"/api/v1/events/{event_id}/snapshot" if path else None,
            )
        )

    def _record(self, frame: Frame) -> None:
        """A recording failure (disk full, encoder gone) stops the recording, not the session."""
        if self._recorder is None:
            return
        try:
            self._recorder.write(frame)
        except Exception:
            log.exception("recording_failed", session_id=str(self.session_id))
            self._close_recording()

    def _close_recording(self) -> None:
        recorder, self._recorder = self._recorder, None
        if recorder is not None:
            try:
                recorder.close()
            except Exception:
                log.exception("recording_close_failed", session_id=str(self.session_id))

    def _process(self, frame: Frame) -> None:
        self._record(frame)
        fused = self.perceptor.process(frame)
        self._last_frame_ts = fused.timestamp
        self._hear(fused)
        framing = self._framing.update(frame, fused) if self._framing is not None else None
        if framing is not None:
            fused.signals.camera_moved = framing.phase == FramingPhase.MOVED
            fused.signals.framing_off = framing.phase == FramingPhase.READJUST
        paused = framing is not None and not framing.monitoring
        if self._tracking is not None:
            for event in self._tracking.take_tracking_events():
                self.sink.emit(event)
        if paused:
            self._window.clear()  # the next activity window starts after the pause
        else:
            self._window.append(fused)
        self._latest = (frame.image, fused)
        previous = self.stats.last_anomaly
        self.sink.emit(
            self._overlay(
                self.session_id,
                fused,
                previous.score if previous else 0.0,
                previous.level if previous else SeverityLevel.NONE,
            )
        )
        count = self.stats.frames + 1
        activity = self.stats.last_activity
        if framing is not None and paused:
            self._paused(frame, fused, count, framing)
            return
        if count % self.classifier.stride == 0:
            activity = self.classifier.predict(list(self._window))
            mean = np.mean([f.vector for f in self._window], axis=0, dtype=np.float64)
            self.sink.emit(
                ActivityEvent(
                    session_id=self.session_id,
                    timestamp=ts_to_dt(fused.timestamp),
                    label=activity.label,
                    confidence=activity.confidence,
                    changed=activity.changed,
                    probabilities=activity.probabilities,
                    model=activity.model,
                    frame_number=fused.sequence,
                    feature_vector=mean.round(4).tolist(),
                )
            )
        anomaly = self.scorer.update(fused, activity)
        self._stats = RunnerStats(count, self._tick(fused), activity, anomaly)
        if anomaly.is_event:
            self._emit_anomaly(frame, fused, anomaly, activity)
        failure = getattr(self.scorer, "calibration_failure", None)
        state: PipelineState = "running" if anomaly.baseline_ready or failure else "calibrating"
        self._maybe_status(
            fused, state, failure or (framing.message if framing is not None else None), framing
        )

    def _hear(self, fused: FusedFeatures) -> None:
        """Sound into the frame's signals. A failing audio branch is switched off, not fatal."""
        if self._audio is None:
            return
        try:
            self._audio.update(fused)
        except Exception:
            log.exception("audio_failed", session_id=str(self.session_id))
            audio, self._audio = self._audio, None
            audio.close()

    def _tick(self, fused: FusedFeatures) -> float:
        self._times.append(fused.timestamp)
        self._latencies.append(fused.latency_ms.get("total", 0.0))
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0

    def _maybe_status(
        self, fused: FusedFeatures, state: PipelineState, message: str | None, framing: FramingState | None
    ) -> None:
        status = framing_status(framing, self._framing.thresholds) if framing and self._framing else None
        if (
            state != self._state
            or message != self._message
            or status != self._framing_status
            or self._status_ts is None
            or fused.timestamp - self._status_ts >= RunnerLimits.status_period_s
        ):
            self._status(state, message, status)

    def _paused(self, frame: Frame, fused: FusedFeatures, count: int, framing: FramingState) -> None:
        """The framing gate holds monitoring: no activity, no rules on these frames. A camera
        move still goes to the scorer, as a frame that only says so (the camera_moved rule)."""
        anomaly = self.stats.last_anomaly
        if framing.phase == FramingPhase.MOVED:
            moved = replace(fused, signals=Signals(camera_moved=True))
            anomaly = self.scorer.update(moved, None)
            if anomaly.is_event:
                self._emit_anomaly(frame, moved, anomaly, None)
        self._stats = RunnerStats(count, self._tick(fused), None, anomaly)
        self._maybe_status(fused, "framing", framing.message, framing)

    def run(self) -> None:
        message = None
        try:
            if not self._opened:
                self.source.open()
            self._status("starting")
            self.sink.emit(
                SessionLifecycleEvent(session_id=self.session_id, event="started", status="active")
            )
            while not self._stopping.is_set():
                frame = self.source.read()
                if frame is not None:
                    self._process(frame)
                elif self.source.exhausted:
                    break
                elif self.source.source_type == SourceType.BROWSER:
                    if getattr(self.source, "last_frame_age_s", 0.0) > RunnerLimits.browser_idle_s:
                        message = "Browser idle for more than 60 seconds"
                        break
                elif self.source.is_live and self._state != "reconnecting":
                    self._status("reconnecting")
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            log.exception("session_failed", session_id=str(self.session_id))
        finally:
            self._close_recording()
            if self._tracking is not None:
                try:
                    for event in self._tracking.finish_tracking():
                        self.sink.emit(event)
                except Exception as exc:
                    self.error = self.error or str(exc) or type(exc).__name__
                    log.exception("tracking_finish_failed", session_id=str(self.session_id))
            for resource in (self.perceptor, self.source, self._audio):
                if resource is None:
                    continue
                try:
                    resource.close()
                except Exception as exc:
                    self.error = self.error or str(exc) or type(exc).__name__
                    log.exception("session_close_failed", session_id=str(self.session_id))
            try:
                self._status("error" if self.error else "stopped", self.error or message)
            except Exception as exc:
                self.error = self.error or str(exc) or type(exc).__name__
                log.exception("terminal_status_failed", session_id=str(self.session_id))
            try:
                self.sink.emit(
                    SessionLifecycleEvent(
                        session_id=self.session_id,
                        timestamp=self._timestamp(),
                        event="ended",
                        status="error" if self.error else "completed",
                        total_frames=self.stats.frames,
                        message=self.error or message,
                    )
                )
            except Exception as exc:
                self.error = self.error or str(exc) or type(exc).__name__
                log.exception("terminal_lifecycle_failed", session_id=str(self.session_id))
