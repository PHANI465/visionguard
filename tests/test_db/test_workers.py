"""Retention purge + summary regeneration against the real test database."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import asyncpg
import pytest

from backend.pipeline.recording import recording_paths
from backend.workers import celery_app
from tests.test_api.conftest import PG_ADMIN_DSN, TEST_DB, Harness

pytestmark = pytest.mark.integration
DSN = PG_ADMIN_DSN.replace("/postgres", f"/{TEST_DB}")


async def _seed(started: datetime, status: str = "completed") -> uuid.UUID:
    sid = uuid.uuid4()
    conn = await asyncpg.connect(DSN)
    await conn.execute(
        "INSERT INTO sessions (id, source_type, source_id, rules_profile, target_fps, status, started_at,"
        " ended_at, total_frames, metadata) VALUES ($1,'webcam','0','exam_strict',5,$2,$3,$4,0,'{}')",
        sid,
        status,
        started,
        None if status == "active" else started + timedelta(minutes=5),
    )
    for i, label in enumerate(["focused_work", "focused_work", "phone_use", "absent"]):
        await conn.execute(
            "INSERT INTO activity_logs (id, session_id, timestamp, activity_label, confidence)"
            " VALUES ($1,$2,$3,$4,0.9)",
            uuid.uuid4(),
            sid,
            started + timedelta(seconds=i),
            label,
        )
    await conn.close()
    return sid


async def _upload(created: datetime, path: Path) -> uuid.UUID:
    uid = uuid.uuid4()
    conn = await asyncpg.connect(DSN)
    await conn.execute(
        "INSERT INTO uploads (id, filename, stored_path, size_bytes, duration_s, fps, width, height,"
        " created_at)"
        " VALUES ($1,'a.mp4',$2,1,1,30,64,48,$3)",
        uid,
        str(path),
        created,
    )
    await conn.close()
    return uid


async def _count(table: str) -> int:
    conn = await asyncpg.connect(DSN)
    n = int(await conn.fetchval(f"SELECT count(*) FROM {table}"))  # test-only, fixed table names
    await conn.close()
    return n


def test_purge_expired_respects_retention(make_harness: Callable[..., Harness], tmp_path: Path) -> None:
    h = make_harness(retention_days=30)
    settings = h.settings
    now = datetime.now(UTC)
    old = asyncio.run(_seed(now - timedelta(days=40)))
    asyncio.run(_seed(now - timedelta(days=40), status="active"))  # running sessions are never purged
    asyncio.run(_seed(now - timedelta(days=1)))
    snap = settings.snapshot_dir / str(old)
    snap.mkdir(parents=True)
    (snap / "e.jpg").write_bytes(b"x")
    recording = recording_paths(settings.recording_dir, old)
    settings.recording_dir.mkdir(parents=True)
    for path in recording:
        path.write_bytes(b"x")
    stale = tmp_path / "stale.mp4"
    stale.write_bytes(b"x")
    asyncio.run(_upload(now - timedelta(days=40), stale))
    asyncio.run(_upload(now, tmp_path / "fresh.mp4"))

    purged = asyncio.run(celery_app.purge_expired_async(settings, now))
    assert purged == 1
    assert asyncio.run(_count("sessions")) == 2
    assert asyncio.run(_count("activity_logs")) == 8  # cascade removed the old session's rows
    assert asyncio.run(_count("uploads")) == 1
    assert not snap.exists()
    assert not any(path.exists() for path in recording)
    assert not stale.exists()
    assert asyncio.run(celery_app.purge_expired_async(settings, now)) == 0


def test_regenerate_summary(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    sid = asyncio.run(_seed(datetime.now(UTC) - timedelta(hours=1)))
    assert asyncio.run(celery_app.regenerate_summary_async(h.settings, sid)) is True
    assert asyncio.run(celery_app.regenerate_summary_async(h.settings, uuid.uuid4())) is False
    active = asyncio.run(_seed(datetime.now(UTC), status="active"))
    assert asyncio.run(celery_app.regenerate_summary_async(h.settings, active)) is False
    admin = h.register_admin()
    report = h.client.get(f"/api/v1/sessions/{sid}/report", headers=admin).json()
    assert report["activity_seconds"] == {"focused_work": 2.0, "phone_use": 1.0, "absent": 1.0}
    assert report["focus_score"] == pytest.approx(66.67, abs=0.01)


def test_celery_tasks_registered() -> None:
    names = set(celery_app.app.tasks)
    assert {
        "backend.workers.celery_app.purge_expired",
        "backend.workers.celery_app.regenerate_summary",
        "backend.pipeline.worker.reprocess_file",
    } <= names
    assert (
        celery_app.app.conf.beat_schedule["retention-purge"]["task"]
        == "backend.workers.celery_app.purge_expired"
    )


def test_task_wrappers_and_replay_resolver(
    make_harness: Callable[..., Harness], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from backend.core.events import ActivityEvent
    from backend.core.types import ActivityLabel
    from tests.test_api.conftest import write_video

    h = make_harness()
    monkeypatch.setattr(celery_app, "get_settings", lambda: h.settings)
    admin = h.register_admin()
    with write_video(tmp_path / "r.mp4").open("rb") as handle:
        upload_id = h.client.post(
            "/api/v1/uploads", headers=admin, files={"file": ("r.mp4", handle, "video/mp4")}
        ).json()["upload_id"]
    sid = h.client.post(
        "/api/v1/sessions",
        headers=admin,
        json={"source_type": "file", "source_id": upload_id, "rules_profile": "self_track", "target_fps": 4},
    ).json()["id"]
    h.wait_for(lambda: h.client.get(f"/api/v1/sessions/{sid}", headers=admin).json()["status"] == "completed")

    assert celery_app.purge_expired() == 0
    assert celery_app.regenerate_summary(sid) is True

    replay = celery_app._resolve_replay(uuid.UUID(sid))
    assert (replay.source_id, replay.target_fps, replay.profile.name) == (upload_id, 4.0, "self_track")
    before = asyncio.run(_count("activity_logs"))
    replay.write_event(
        ActivityEvent(
            session_id=uuid.UUID(sid),
            label=ActivityLabel.READING,
            confidence=0.8,
            changed=True,
            model="t",
            frame_number=1,
        )
    )
    assert asyncio.run(_count("activity_logs")) == before + 1

    webcam = asyncio.run(_seed(datetime.now(UTC)))
    with pytest.raises(ValueError, match="not a file session"):
        celery_app._resolve_replay(webcam)
    asyncio.run(_set_profile(uuid.UUID(sid), "deleted_profile"))
    with pytest.raises(ValueError, match="no longer exists"):
        celery_app._resolve_replay(uuid.UUID(sid))


async def _set_profile(sid: uuid.UUID, profile: str) -> None:
    conn = await asyncpg.connect(DSN)
    await conn.execute("UPDATE sessions SET rules_profile=$2 WHERE id=$1", sid, profile)
    await conn.close()
