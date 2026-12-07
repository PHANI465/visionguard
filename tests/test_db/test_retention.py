"""Retention (D3 part 3): dry run = real run, purge status, the schedule and its lock."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import fakeredis
import pytest

from backend.api.schemas import PurgeReport, RetentionStatus
from backend.db.engine import make_engine, make_sessionmaker
from backend.pipeline.recording import recording_paths
from backend.retention import Schedule, due, last_slot, purge, read_status, run_due, scheduler
from tests.test_api.conftest import Harness
from tests.test_db.test_workers import _count, _seed, _upload

pytestmark = pytest.mark.integration


def seed_expired(h: Harness, tmp_path: Path, now: datetime) -> uuid.UUID:
    """One expired finished session with a snapshot and a recording, one active, one recent,
    one stale upload and one fresh one."""
    old = asyncio.run(_seed(now - timedelta(days=40)))
    asyncio.run(_seed(now - timedelta(days=40), status="active"))
    asyncio.run(_seed(now - timedelta(days=1)))
    snap = h.settings.snapshot_dir / str(old)
    snap.mkdir(parents=True)
    (snap / "e.jpg").write_bytes(b"x" * 100)
    h.settings.recording_dir.mkdir(parents=True, exist_ok=True)
    for path in recording_paths(h.settings.recording_dir, old):
        path.write_bytes(b"y" * 1000)
    stale = tmp_path / "stale.mp4"
    stale.write_bytes(b"z" * 10)
    asyncio.run(_upload(now - timedelta(days=40), stale))
    asyncio.run(_upload(now, tmp_path / "fresh.mp4"))
    return old


async def _purge(h: Harness, now: datetime, dry_run: bool) -> PurgeReport:
    engine = make_engine(h.settings.database_url)
    try:
        async with make_sessionmaker(engine)() as db:
            return await purge(db, h.settings, now=now, dry_run=dry_run)
    finally:
        await engine.dispose()


def test_the_dry_run_reports_exactly_what_the_purge_deletes(
    make_harness: Callable[..., Harness], tmp_path: Path
) -> None:
    h = make_harness(retention_days=30)
    now = datetime.now(UTC)
    old = seed_expired(h, tmp_path, now)
    preview = asyncio.run(_purge(h, now, dry_run=True))
    assert preview.dry_run
    assert (preview.sessions, preview.uploads) == (1, 1)
    assert preview.snapshot_bytes == 100
    assert preview.recording_bytes == 1000 * len(recording_paths(h.settings.recording_dir, old))
    assert preview.upload_bytes == 10
    assert asyncio.run(_count("sessions")) == 3  # nothing deleted
    assert (tmp_path / "stale.mp4").exists()

    real = asyncio.run(_purge(h, now, dry_run=False))
    assert real.model_dump(exclude={"dry_run"}) == preview.model_dump(exclude={"dry_run"})
    assert asyncio.run(_count("sessions")) == 2
    assert asyncio.run(_count("uploads")) == 1
    assert not (tmp_path / "stale.mp4").exists()
    assert asyncio.run(_purge(h, now, dry_run=True)).sessions == 0


def test_the_api_reports_the_last_purge_and_purges_for_admins(
    make_harness: Callable[..., Harness], tmp_path: Path
) -> None:
    h = make_harness(retention_days=30)
    admin = h.register_admin()
    viewer = h.add_user(admin, "vic", "viewer")
    seed_expired(h, tmp_path, datetime.now(UTC))
    before = h.client.get("/api/v1/config/retention", headers=viewer).json()
    assert before["retention_days"] == 30
    assert before["last_purge_at"] is None
    assert h.client.post("/api/v1/config/retention/purge", headers=viewer).status_code == 403
    preview = h.client.post("/api/v1/config/retention/purge", headers=admin).json()
    assert preview["dry_run"] is True  # the default
    assert preview["sessions"] == 1
    assert asyncio.run(_count("sessions")) == 3
    done = h.client.post("/api/v1/config/retention/purge?dry_run=false", headers=admin).json()
    assert done["sessions"] == 1
    after = h.client.get("/api/v1/config/retention", headers=viewer).json()
    assert after["last_purged_sessions"] == 1
    assert after["last_purge_at"] is not None


def test_slots_and_due() -> None:
    schedule = Schedule(hour_utc=3, minute=15)
    morning = datetime(2026, 12, 6, 2, 0, tzinfo=UTC)
    assert last_slot(morning, schedule) == datetime(2026, 12, 5, 3, 15, tzinfo=UTC)
    later = datetime(2026, 12, 6, 3, 15, tzinfo=UTC)
    assert last_slot(later, schedule) == later
    assert due(later, None, schedule)
    assert due(later, datetime(2026, 12, 6, 3, 0, tzinfo=UTC), schedule)  # before today's slot
    assert not due(later, datetime(2026, 12, 6, 3, 15, tzinfo=UTC), schedule)


def test_one_purge_per_slot_across_processes(make_harness: Callable[..., Harness], tmp_path: Path) -> None:
    h = make_harness(retention_days=30)
    now = datetime.now(UTC)
    seed_expired(h, tmp_path, now)
    redis = fakeredis.FakeAsyncRedis()

    async def go() -> tuple[PurgeReport | None, PurgeReport | None, RetentionStatus]:
        engine = make_engine(h.settings.database_url)
        sessionmaker = make_sessionmaker(engine)
        try:
            first = await run_due(sessionmaker, redis, h.settings, now=now)
            await redis.flushall()  # even without the lock, the status says this slot is done
            second = await run_due(sessionmaker, redis, h.settings, now=now)
            async with sessionmaker() as db:
                status = await read_status(db)
            return first, second, status
        finally:
            await engine.dispose()

    first, second, status = asyncio.run(go())
    assert first is not None
    assert second is None
    assert status.last_purged_sessions == 1


def test_a_slot_taken_by_another_process_is_skipped(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(retention_days=30)
    now = datetime.now(UTC)
    redis = fakeredis.FakeAsyncRedis()

    async def go() -> PurgeReport | None:
        await redis.set(f"visionguard:retention:{last_slot(now):%Y%m%dT%H%M}", "1")
        engine = make_engine(h.settings.database_url)
        try:
            return await run_due(make_sessionmaker(engine), redis, h.settings, now=now)
        finally:
            await engine.dispose()

    assert asyncio.run(go()) is None


def test_the_scheduler_checks_then_sleeps_and_survives_failures(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(retention_days=30)
    sleeps: list[float] = []

    class StopLoopError(Exception):
        pass

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 2:
            raise StopLoopError

    class BrokenRedis(fakeredis.FakeAsyncRedis):
        async def set(self, *args: object, **kwargs: object) -> bool:  # type: ignore[override]  # a fake that only fails
            raise RuntimeError("boom")

    async def go() -> None:
        engine = make_engine(h.settings.database_url)
        try:
            await scheduler(
                make_sessionmaker(engine), BrokenRedis(), h.settings, Schedule(check_every_s=7), sleep
            )
        finally:
            await engine.dispose()

    with pytest.raises(StopLoopError):
        asyncio.run(go())
    assert sleeps == [7, 7]  # a failed check is logged and retried
