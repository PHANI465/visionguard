"""Process-wide objects created in the app lifespan and reached via ``request.app.state.vg``."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Protocol

from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from backend.config import Settings
from backend.core.protocols import BrowserFrameSource, SnapshotStore
from backend.core.rules import RuleProfile
from backend.core.types import ActivityPrediction, AnomalyResult, FusedFeatures, ImageArray, SourceType
from backend.events.bus import EventBus


class LiveStats(Protocol):
    """backend.pipeline.runner.RunnerStats (read-only view)."""

    @property
    def fps(self) -> float: ...

    @property
    def last_activity(self) -> ActivityPrediction | None: ...

    @property
    def last_anomaly(self) -> AnomalyResult | None: ...


class LiveSession(Protocol):
    """What the API needs from a running session (backend.pipeline.runner.SessionRunner)."""

    error: str | None

    def is_alive(self) -> bool: ...

    def latest_frame(self) -> tuple[ImageArray, FusedFeatures] | None: ...

    @property
    def stats(self) -> LiveStats: ...


class SessionManager(Protocol):
    """backend.pipeline.manager.PipelineManager, or a test double."""

    settings: Settings

    def start(
        self,
        session_id: uuid.UUID | str,
        source_type: SourceType,
        source_id: str,
        target_fps: float,
        profile: RuleProfile,
        *,
        record: bool = False,
        audio: bool = False,
    ) -> LiveSession: ...

    def stop(self, session_id: uuid.UUID | str) -> None: ...

    def get(self, session_id: uuid.UUID | str) -> LiveSession | None: ...

    def browser_source(self, session_id: uuid.UUID | str) -> object | None: ...

    def active_ids(self) -> list[uuid.UUID]: ...

    def shutdown(self, timeout: float = 5.0) -> None: ...


@dataclass
class AppState:
    settings: Settings
    engine: AsyncEngine
    sessionmaker: async_sessionmaker[AsyncSession]
    redis: Redis
    bus: EventBus
    manager: SessionManager
    snapshots: SnapshotStore
    models_ready: dict[str, bool] = field(default_factory=dict)

    def browser_ingest(self, session_id: uuid.UUID) -> BrowserFrameSource | None:
        source = self.manager.browser_source(session_id)
        return source if isinstance(source, BrowserFrameSource) else None
