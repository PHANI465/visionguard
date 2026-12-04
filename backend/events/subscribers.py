"""EventBus subscribers: batched Postgres writer and Redis fan-out for WebSockets."""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.core.events import ActivityEvent, AnomalyEvent, SessionLifecycleEvent, StatusEvent, VGEvent
from backend.db import queries
from backend.db.models import ActivityLog, AnomalyEventRow, Session

log = structlog.get_logger()


@dataclass(frozen=True)
class WriterLimits:
    flush_interval_s: float = 0.5
    batch_rows: int = 100


def channel(session_id: object) -> str:
    return f"vg:session:{session_id}"


def last_key(session_id: object, kind: str) -> str:
    return f"vg:session:{session_id}:last:{kind}"


def snapshot_url(event: AnomalyEvent) -> str | None:
    return f"/api/v1/events/{event.event_id}/snapshot" if event.snapshot_path else None


class DbWriter:
    """Persists activity/anomaly rows in batches; finalizes sessions on their 'ended' event."""

    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self.sessionmaker = sessionmaker
        self._activity: list[dict[str, object]] = []
        self._anomaly: list[dict[str, object]] = []
        self._task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        self._task = asyncio.create_task(self._periodic(), name="db-writer")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        await self.flush()

    async def _periodic(self) -> None:
        while True:
            await asyncio.sleep(WriterLimits.flush_interval_s)
            try:
                await self.flush()
            except Exception:
                log.exception("db_flush_failed")

    async def __call__(self, event: VGEvent) -> None:
        if isinstance(event, ActivityEvent):
            self._activity.append(
                {
                    "session_id": event.session_id,
                    "timestamp": event.timestamp,
                    "activity_label": event.label.value,
                    "confidence": event.confidence,
                    "feature_vector": event.feature_vector,
                    "frame_number": event.frame_number,
                    "model": event.model,
                }
            )
        elif isinstance(event, AnomalyEvent):
            self._anomaly.append(
                {
                    "id": event.event_id,
                    "session_id": event.session_id,
                    "timestamp": event.timestamp,
                    "severity_score": event.severity,
                    "severity_level": event.level.value,
                    "flags": event.flags,
                    "rule_score": event.rule_score,
                    "deviation_score": event.deviation_score,
                    "activity_label": event.activity_label.value if event.activity_label else None,
                    "frame_number": event.frame_number,
                    "snapshot_path": event.snapshot_path,
                    "metadata": {"new_flags": event.new_flags},
                }
            )
        elif isinstance(event, SessionLifecycleEvent) and event.event == "ended":
            await self.flush()
            await self._finish(event)
            return
        if len(self._activity) + len(self._anomaly) >= WriterLimits.batch_rows:
            await self.flush()

    async def flush(self) -> None:
        async with self._lock:
            activity, self._activity = self._activity, []
            anomaly, self._anomaly = self._anomaly, []
            if not activity and not anomaly:
                return
            async with self.sessionmaker() as db:
                if activity:
                    await db.execute(insert(ActivityLog), activity)
                if anomaly:
                    await db.execute(insert(AnomalyEventRow), anomaly)
                await db.commit()

    async def _finish(self, event: SessionLifecycleEvent) -> None:
        async with self.sessionmaker() as db:
            session = await db.get(Session, event.session_id)
            if session is None:
                return
            if session.status == "active":
                session.status = event.status if event.status != "active" else "completed"
                session.ended_at = event.timestamp if event.timestamp else datetime.now(UTC)
                session.ended_at = max(session.ended_at, session.started_at)
                if event.status == "error":
                    session.error_message = event.message
            session.total_frames = max(session.total_frames, event.total_frames)
            await queries.store_summary(db, session)
            await db.commit()
        log.info("session_finished", session_id=str(event.session_id), status=event.status)


class RedisPublisher:
    """Publishes every event to ``vg:session:{id}`` and caches the latest status/activity."""

    CACHE_TTL_S = 6 * 3600

    def __init__(self, redis: Redis) -> None:
        self.redis = redis

    async def __call__(self, event: VGEvent) -> None:
        if isinstance(event, AnomalyEvent) and event.snapshot_path and not event.snapshot_url:
            event = event.model_copy(update={"snapshot_url": snapshot_url(event)})
        data = json.dumps(event.model_dump(mode="json"), separators=(",", ":"))
        try:
            pipe = self.redis.pipeline()
            pipe.publish(channel(event.session_id), data)
            if isinstance(event, StatusEvent | ActivityEvent):
                pipe.set(last_key(event.session_id, event.type), data, ex=self.CACHE_TTL_S)
            await pipe.execute()
        except RedisError:
            log.warning("redis_publish_failed", type=event.type, session_id=str(event.session_id))
