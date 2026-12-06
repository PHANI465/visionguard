"""Celery app: nightly retention purge, summary regeneration, offline file replay.

    celery -A backend.workers.celery_app worker --pool=solo   (Windows needs --pool=solo)
    celery -A backend.workers.celery_app beat

Reuses stream B's Celery app (``backend.pipeline.worker.app``) so there is one
broker configuration and B's ``reprocess_file`` task is registered here too.
"""

from __future__ import annotations

import asyncio
import shutil
import uuid
from collections.abc import Coroutine
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar

import anyio
import structlog
from celery.schedules import crontab
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.api.services import get_profile, get_retention
from backend.config import Settings, get_settings
from backend.core.events import VGEvent
from backend.db import queries
from backend.db.engine import make_engine, make_sessionmaker
from backend.db.models import Session, Upload
from backend.pipeline import worker as pipeline_worker
from backend.pipeline.recording import remove_recording
from backend.pipeline.worker import FileReplay

log = structlog.get_logger()
app = pipeline_worker.app
T = TypeVar("T")


@dataclass(frozen=True)
class Schedule:
    retention_hour_utc: int = 3
    retention_minute: int = 15


app.conf.update(
    timezone="UTC",
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    beat_schedule={
        "retention-purge": {
            "task": "backend.workers.celery_app.purge_expired",
            "schedule": crontab(hour=Schedule.retention_hour_utc, minute=Schedule.retention_minute),
        }
    },
)


def _run(coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


async def _with_db(settings: Settings) -> tuple[Any, async_sessionmaker[AsyncSession]]:
    engine = make_engine(settings.database_url)
    return engine, make_sessionmaker(engine)


async def purge_expired_async(settings: Settings, now: datetime | None = None) -> int:
    """Delete sessions (rows cascade) and their snapshots older than retention_days; also stale uploads."""
    engine, sessionmaker = await _with_db(settings)
    try:
        async with sessionmaker() as db:
            retention = await get_retention(db, settings)
            cutoff = (now or datetime.now(UTC)) - timedelta(days=retention.retention_days)
            expired = list(
                (
                    await db.execute(
                        select(Session.id).where(Session.status != "active", Session.started_at < cutoff)
                    )
                ).scalars()
            )
            if expired:
                await db.execute(delete(Session).where(Session.id.in_(expired)))
            uploads = list((await db.execute(select(Upload).where(Upload.created_at < cutoff))).scalars())
            in_use = set(
                (
                    await db.execute(
                        select(Session.source_id).where(
                            Session.source_type == "file", Session.status == "active"
                        )
                    )
                ).scalars()
            )
            for upload in uploads:
                if str(upload.id) not in in_use:
                    await db.delete(upload)
            await db.commit()
        for session_id in expired:
            shutil.rmtree(settings.snapshot_dir / str(session_id), ignore_errors=True)
            remove_recording(settings.recording_dir, session_id)
        for upload in uploads:
            if str(upload.id) not in in_use:
                await anyio.Path(upload.stored_path).unlink(missing_ok=True)
        log.info("retention_purge", sessions=len(expired), cutoff=cutoff.isoformat())
        return len(expired)
    finally:
        await engine.dispose()


async def regenerate_summary_async(settings: Settings, session_id: uuid.UUID) -> bool:
    engine, sessionmaker = await _with_db(settings)
    try:
        async with sessionmaker() as db:
            session = await db.get(Session, session_id)
            if session is None or session.status == "active":
                return False
            await queries.store_summary(db, session)
            await db.commit()
            return True
    finally:
        await engine.dispose()


def _purge_expired() -> int:
    return _run(purge_expired_async(get_settings()))


def _regenerate_summary(session_id: str) -> bool:
    return _run(regenerate_summary_async(get_settings(), uuid.UUID(session_id)))


# celery is untyped: register by assignment (as backend.pipeline.worker does) instead of decorating.
purge_expired = app.task(name="backend.workers.celery_app.purge_expired")(_purge_expired)
regenerate_summary = app.task(name="backend.workers.celery_app.regenerate_summary")(_regenerate_summary)


def _resolve_replay(session_id: uuid.UUID) -> FileReplay:
    """Resolver for B's reprocess_file: stored session params + a synchronous DB writer."""
    settings = get_settings()

    async def load() -> tuple[str, float, Any]:
        engine, sessionmaker = await _with_db(settings)
        try:
            async with sessionmaker() as db:
                session = await db.get(Session, session_id)
                if session is None or session.source_type != "file":
                    raise ValueError(f"{session_id} is not a file session")
                profile = await get_profile(db, session.rules_profile)
                if profile is None:
                    raise ValueError(f"profile {session.rules_profile!r} no longer exists")
                return session.source_id, session.target_fps, profile
        finally:
            await engine.dispose()

    source_id, fps, profile = _run(load())

    def write(event: VGEvent) -> None:
        from backend.events.subscribers import DbWriter

        async def _write() -> None:
            engine, sessionmaker = await _with_db(settings)
            try:
                writer = DbWriter(sessionmaker)
                await writer(event)
                await writer.flush()
            finally:
                await engine.dispose()

        _run(_write())

    return FileReplay(source_id, fps, profile, write)


pipeline_worker.configure_reprocessing(_resolve_replay)
