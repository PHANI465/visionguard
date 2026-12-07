"""Retention: purge finished sessions (rows cascade), their snapshots and recordings, and stale
uploads older than ``retention_days``, on a daily schedule (D3 part 3).

One code path serves the scheduled purge, the Celery task, the admin's "purge now", and the
dry run, which reports the same numbers without deleting anything.

Scheduling (``Settings.retention_scheduler``):

* ``in_process`` (dev default): the API lifespan checks every ``check_every_s`` and purges once
  the most recent daily slot (``hour_utc``:``minute`` UTC) has passed since the last purge. That
  includes a catch-up at startup when a slot was missed. A Redis ``SET NX`` lock per slot makes
  one purge per slot across API processes and alongside Celery beat.
* ``celery`` (prod compose): only Celery beat triggers it.
* ``off``: only the admin endpoint purges.
"""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import anyio
import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.api.schemas import PurgeReport, RetentionStatus
from backend.api.services import get_retention
from backend.config import Settings
from backend.db.models import AppSetting, Session, Upload
from backend.pipeline.recording import recording_paths, remove_recording

log = structlog.get_logger()

STATUS_KEY = "retention_status"


@dataclass(frozen=True)
class Schedule:
    hour_utc: int = 3
    minute: int = 15
    check_every_s: float = 600.0
    lock_ttl_s: int = 2 * 24 * 3600


def _tree_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _file_bytes(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def _sizes(settings: Settings, sessions: list[uuid.UUID], uploads: list[Upload]) -> tuple[int, int, int]:
    snapshots = sum(_tree_bytes(settings.snapshot_dir / str(s)) for s in sessions)
    recordings = sum(_file_bytes(p) for s in sessions for p in recording_paths(settings.recording_dir, s))
    upload_bytes = sum(_file_bytes(Path(u.stored_path)) for u in uploads)
    return snapshots, recordings, upload_bytes


async def read_status(db: AsyncSession) -> RetentionStatus:
    row = await db.get(AppSetting, STATUS_KEY)
    return RetentionStatus.model_validate(row.value) if row is not None else RetentionStatus()


async def _write_status(db: AsyncSession, status: RetentionStatus) -> None:
    value = status.model_dump(mode="json")
    row = await db.get(AppSetting, STATUS_KEY)
    if row is None:
        db.add(AppSetting(key=STATUS_KEY, value=value))
    else:
        row.value = value


async def purge(
    db: AsyncSession, settings: Settings, *, now: datetime | None = None, dry_run: bool = False
) -> PurgeReport:
    now = now or datetime.now(UTC)
    retention = await get_retention(db, settings)
    cutoff = now - timedelta(days=retention.retention_days)
    expired = list(
        (
            await db.execute(
                select(Session.id).where(Session.status != "active", Session.started_at < cutoff)
            )
        ).scalars()
    )
    in_use = set(
        (
            await db.execute(
                select(Session.source_id).where(Session.source_type == "file", Session.status == "active")
            )
        ).scalars()
    )
    uploads = [
        u
        for u in (await db.execute(select(Upload).where(Upload.created_at < cutoff))).scalars()
        if str(u.id) not in in_use
    ]
    snapshot_bytes, recording_bytes, upload_bytes = await anyio.to_thread.run_sync(
        _sizes, settings, expired, uploads
    )
    report = PurgeReport(
        dry_run=dry_run,
        ran_at=now,
        cutoff=cutoff,
        sessions=len(expired),
        uploads=len(uploads),
        snapshot_bytes=snapshot_bytes,
        recording_bytes=recording_bytes,
        upload_bytes=upload_bytes,
    )
    if dry_run:
        return report
    if expired:
        await db.execute(delete(Session).where(Session.id.in_(expired)))
    paths = [Path(u.stored_path) for u in uploads]
    for upload in uploads:
        await db.delete(upload)
    await _write_status(db, RetentionStatus(last_purge_at=now, last_purged_sessions=len(expired)))
    await db.commit()
    for session_id in expired:
        shutil.rmtree(settings.snapshot_dir / str(session_id), ignore_errors=True)
        remove_recording(settings.recording_dir, session_id)
    for path in paths:
        await anyio.Path(path).unlink(missing_ok=True)
    log.info("retention_purge", sessions=len(expired), uploads=len(uploads), cutoff=cutoff.isoformat())
    return report


def last_slot(now: datetime, schedule: Schedule = Schedule()) -> datetime:
    """The most recent daily purge time at or before ``now``."""
    slot = now.replace(hour=schedule.hour_utc, minute=schedule.minute, second=0, microsecond=0)
    return slot if slot <= now else slot - timedelta(days=1)


def due(now: datetime, last_purge_at: datetime | None, schedule: Schedule = Schedule()) -> bool:
    return last_purge_at is None or last_purge_at < last_slot(now, schedule)


async def run_due(
    sessionmaker: async_sessionmaker[AsyncSession],
    redis: Redis,
    settings: Settings,
    now: datetime | None = None,
    schedule: Schedule = Schedule(),
) -> PurgeReport | None:
    """Purge if a slot has passed since the last purge and no other process has taken it."""
    now = now or datetime.now(UTC)
    async with sessionmaker() as db:
        if not due(now, (await read_status(db)).last_purge_at, schedule):
            return None
    key = f"visionguard:retention:{last_slot(now, schedule):%Y%m%dT%H%M}"
    try:
        if not await redis.set(key, "1", nx=True, ex=schedule.lock_ttl_s):
            return None  # another process has this slot
    except RedisError:
        log.warning("retention_lock_unavailable")  # one process purging twice is harmless
    async with sessionmaker() as db:
        return await purge(db, settings, now=now)


async def scheduler(
    sessionmaker: async_sessionmaker[AsyncSession],
    redis: Redis,
    settings: Settings,
    schedule: Schedule = Schedule(),
    sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
) -> None:
    """The in-process schedule: runs until cancelled; a failed check is logged and retried."""
    while True:
        try:
            await run_due(sessionmaker, redis, settings, schedule=schedule)
        except Exception:
            log.exception("retention_purge_failed")
        await sleep(schedule.check_every_s)
