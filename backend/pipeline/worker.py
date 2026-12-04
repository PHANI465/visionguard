"""File replay worker. On Windows run `celery -A backend.pipeline.worker worker --pool=solo`.

Stream D calls configure_reprocessing in the worker process during bootstrap.
The resolver supplies the stored session parameters and a synchronous DB writer
bound to that replay. The writer is invoked on the session thread.
"""

from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from celery import Celery

from backend.config import get_settings
from backend.core.events import VGEvent
from backend.core.protocols import SnapshotStore
from backend.core.rules import RuleProfile
from backend.core.types import SourceType
from backend.pipeline.manager import PipelineManager

app = Celery("visionguard", broker=get_settings().redis_url)


@dataclass(frozen=True)
class FileReplay:
    source_id: str
    target_fps: float
    profile: RuleProfile
    write_event: Callable[[VGEvent], None]
    snapshots: SnapshotStore | None = None


@dataclass
class _DatabaseSink:
    write: Callable[[VGEvent], None]

    def emit(self, event: VGEvent) -> None:
        if event.type in ("activity", "anomaly", "session"):
            self.write(event)


_resolve: Callable[[UUID], FileReplay] | None = None


def configure_reprocessing(resolve: Callable[[UUID], FileReplay]) -> None:
    global _resolve
    _resolve = resolve


def _reprocess_file(session_id: str) -> int:
    if _resolve is None:
        raise RuntimeError("Configure the file replay resolver and DB writer in the worker process")
    sid = UUID(session_id)
    replay = _resolve(sid)
    manager = PipelineManager(get_settings(), _DatabaseSink(replay.write_event), replay.snapshots)
    try:
        runner = manager.start(sid, SourceType.FILE, replay.source_id, replay.target_fps, replay.profile)
        runner.join()
        if runner.error:
            raise RuntimeError(runner.error)
        return runner.stats.frames
    finally:
        manager.shutdown()


reprocess_file = app.task(name="backend.pipeline.worker.reprocess_file")(_reprocess_file)
