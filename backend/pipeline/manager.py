from collections.abc import Callable
from contextlib import ExitStack
from threading import RLock
from typing import Protocol, runtime_checkable
from uuid import UUID

import structlog

from backend.activity.hybrid import build_classifier
from backend.anomaly.scorer import build_scorer
from backend.audio.monitor import AudioMonitor
from backend.config import Settings
from backend.core.protocols import AudioSource, EventSink, FrameSource, Perceptor, SnapshotStore, SourceError
from backend.core.rules import RuleProfile
from backend.core.types import SourceType
from backend.perception.framing import FramingGate
from backend.pipeline.recording import SessionRecorder
from backend.pipeline.runner import OverlayBuilder, SessionRunner

log = structlog.get_logger()


class CapacityError(RuntimeError):
    """No session slot is available."""


@runtime_checkable
class BrowserIngest(Protocol):
    def push_jpeg(self, data: bytes, received_ts: float) -> bool: ...


SourceFactory = Callable[[SourceType, str, float, Settings], FrameSource]
PerceptorFactory = Callable[[Settings], Perceptor]


def build_source(
    source_type: SourceType, source_id: str, target_fps: float, settings: Settings
) -> FrameSource:
    from backend.capture.sources import open_source

    source: FrameSource = open_source(source_type, source_id, target_fps, settings)
    return source


def build_perceptor(settings: Settings) -> Perceptor:
    if settings.release_staging_dir is not None:
        # Opt-in staging release control (VG-03): bind the active gesture release now, at
        # perceptor construction, or raise ReleaseNotReadyError. Unset, nothing below changes.
        from backend.model_release.runtime import build_staged_perceptor

        staged: Perceptor = build_staged_perceptor(settings)
        return staged
    from backend.perception.perceptor import build_perceptor as factory

    perceptor: Perceptor = factory(settings)
    return perceptor


class PipelineManager:
    def __init__(
        self,
        settings: Settings,
        sink: EventSink,
        snapshots: SnapshotStore | None = None,
        perceptor_factory: PerceptorFactory = build_perceptor,
        source_factory: SourceFactory = build_source,
        *,
        overlay_builder: OverlayBuilder | None = None,
    ) -> None:
        self.settings = settings
        self.sink = sink
        self.snapshots = snapshots
        self.perceptor_factory = perceptor_factory
        self.source_factory = source_factory
        self.overlay_builder = overlay_builder
        self._sessions: dict[UUID, SessionRunner] = {}
        self._lock = RLock()
        self._closed = False

    def start(
        self,
        session_id: UUID | str,
        source_type: SourceType,
        source_id: str,
        target_fps: float,
        profile: RuleProfile,
        *,
        record: bool = False,
        audio: bool = False,
    ) -> SessionRunner:
        key = UUID(str(session_id))
        with self._lock, ExitStack() as resources:
            self._sessions = {k: v for k, v in self._sessions.items() if v.is_alive()}
            if (
                self._closed
                or key in self._sessions
                or len(self._sessions) >= self.settings.max_concurrent_sessions
            ):
                raise CapacityError("Manager is closed, session already active, or session capacity reached")
            settings = self.settings.model_copy(update={"target_fps": target_fps})
            try:
                source = self.source_factory(source_type, source_id, target_fps, settings)
                resources.callback(source.close)
                source.open()
            except Exception as exc:
                raise SourceError(f"Could not open {source_type.value} source: {exc}") from exc
            perceptor = self.perceptor_factory(settings)
            resources.callback(perceptor.close)
            runner = SessionRunner(
                key,
                source,
                perceptor,
                build_classifier(settings),
                build_scorer(profile, settings),
                self.sink,
                self.snapshots,
                settings,
                settings.save_flagged_frames,
                overlay_builder=self.overlay_builder,
                source_opened=True,
                recorder=SessionRecorder(settings.recording_dir, key, target_fps) if record else None,
                framing=FramingGate() if settings.framing_gate_enabled and source.is_live else None,
                audio=self._audio(source, settings) if audio else None,
            )
            runner.start()
            resources.pop_all()
            self._sessions[key] = runner
            return runner

    @staticmethod
    def _audio(source: FrameSource, settings: Settings) -> AudioMonitor | None:
        """Sound monitoring when the source carries sound and the YAMNet model is installed."""
        model = settings.models_dir / "yamnet.tflite"
        if not settings.audio_enabled or not isinstance(source, AudioSource) or not model.is_file():
            log.info("audio_unavailable", source=source.source_type.value, model=model.is_file())
            return None
        from backend.audio.analyzer import YamnetAnalyzer  # MediaPipe audio: only when used

        return AudioMonitor(source, YamnetAnalyzer(model))

    def stop(self, session_id: UUID | str) -> None:
        runner = self.get(session_id)
        if runner is not None:
            runner.stop()
            runner.join(timeout=5.0)

    def get(self, session_id: UUID | str) -> SessionRunner | None:
        with self._lock:
            return self._sessions.get(UUID(str(session_id)))

    def browser_source(self, session_id: UUID | str) -> BrowserIngest | None:
        runner = self.get(session_id)
        if (
            runner
            and runner.is_alive()
            and runner.source.source_type == SourceType.BROWSER
            and isinstance(runner.source, BrowserIngest)
        ):
            return runner.source
        return None

    def active_ids(self) -> list[UUID]:
        with self._lock:
            return [k for k, v in self._sessions.items() if v.is_alive()]

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._closed = True
            sessions = list(self._sessions.values())
        for runner in sessions:
            runner.stop()
        for runner in sessions:
            runner.join(timeout)
