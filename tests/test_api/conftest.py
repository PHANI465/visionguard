"""API integration fixtures: real Postgres (test DB), fakeredis, real PipelineManager with scripted I/O.

Needs the dev Postgres from `docker compose up -d` (localhost:55432). Tests are
marked ``integration`` and skipped with a clear reason when Postgres is down.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Container, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import asyncpg
import fakeredis
import httpx
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from backend.audio.sources import AudioChunks
from backend.config import ROOT_DIR, Settings
from backend.core.protocols import EventSink, SnapshotStore
from backend.core.testing import make_fused
from backend.core.types import FloatArray, Frame, FusedFeatures, SourceType
from backend.main import create_app
from backend.pipeline.manager import PipelineManager

PG_ADMIN_DSN = "postgresql://visionguard:visionguard@localhost:55432/postgres"
TEST_DB = "visionguard_test"
TEST_URL = f"postgresql+asyncpg://visionguard:visionguard@localhost:55432/{TEST_DB}"
TABLES = (
    "person_events, phone_episodes, anomaly_events, activity_logs, session_summaries, sessions, "
    "uploads, webhooks, rules_profiles, refresh_tokens, app_settings, users"
)
PASSWORD = "correct-horse-battery"

pytestmark = pytest.mark.integration


async def _ensure_database() -> None:
    conn = await asyncpg.connect(PG_ADMIN_DSN, timeout=3)
    try:
        exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", TEST_DB)
        if not exists:
            await conn.execute(f'CREATE DATABASE "{TEST_DB}"')
    finally:
        await conn.close()


@pytest.fixture(scope="session")
def migrated_db() -> str:
    try:
        asyncio.run(_ensure_database())
    except (OSError, asyncpg.PostgresError, TimeoutError) as exc:
        pytest.skip(f"Postgres not reachable on localhost:55432 ({exc}); run `docker compose up -d`")
    cfg = Config(str(ROOT_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT_DIR / "backend" / "db" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", TEST_URL)
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    return TEST_URL


async def _truncate() -> None:
    conn = await asyncpg.connect(PG_ADMIN_DSN.replace("/postgres", f"/{TEST_DB}"))
    try:
        await conn.execute(f"TRUNCATE {TABLES} CASCADE")
    finally:
        await conn.close()


# --------------------------------------------------------------------------- scripted pipeline I/O


@dataclass
class Script:
    """What the scripted perceptor reports per frame sequence."""

    phone_frames: Container[int] = range(15, 30)
    second_person_frames: range = range(0, 0)
    file_frames: int = 60
    live_frames: int = 40
    fail_open: bool = False


class ScriptedSource:
    def __init__(self, source_type: SourceType, source_id: str, fps: float, script: Script) -> None:
        self.source_type = source_type
        self.source_id = source_id
        self.is_live = source_type != SourceType.FILE
        self.exhausted = False
        self.frames_dropped = 0
        self._fps = fps
        self._script = script
        self._t0 = time.time()
        self._i = 0
        self._pushed: list[float] = []
        self._lock = threading.Lock()
        self._arrival = time.monotonic()
        self._audio = AudioChunks()

    def open(self) -> None:
        from backend.core.protocols import SourceError

        if self._script.fail_open:
            raise SourceError("camera 7 not found")

    def _frame(self, ts: float) -> Frame:
        frame = Frame(np.zeros((36, 64, 3), dtype=np.uint8), ts, self.source_id, self._i)
        self._i += 1
        return frame

    def read(self, timeout_s: float = 1.0) -> Frame | None:
        if self.source_type == SourceType.BROWSER:
            with self._lock:
                ts = self._pushed.pop(0) if self._pushed else None
            if ts is None:
                time.sleep(0.005)
                return None
            return self._frame(ts)
        limit = self._script.file_frames if not self.is_live else self._script.live_frames
        if self._i >= limit:
            if not self.is_live:
                self.exhausted = True
            else:
                time.sleep(0.005)
            return None
        if self.is_live:
            time.sleep(0.002)
        return self._frame(self._t0 + self._i / self._fps)

    def push_jpeg(self, data: bytes, received_ts: float) -> bool:
        if not data:
            return False
        with self._lock:
            self._pushed.append(received_ts)
            self._arrival = time.monotonic()
        return True

    def push_audio(self, pcm16: bytes, sample_rate: int, received_ts: float) -> bool:
        return self._audio.push_pcm16(pcm16, sample_rate, received_ts)

    def audio_until(self, ts: float) -> list[tuple[FloatArray, float]]:
        return self._audio.take()

    @property
    def last_frame_age_s(self) -> float:
        return time.monotonic() - self._arrival

    def close(self) -> None:
        self.exhausted = True


class ScriptedPerceptor:
    def __init__(self, script: Script) -> None:
        self.script = script

    def process(self, frame: Frame) -> FusedFeatures:
        phone = frame.sequence in self.script.phone_frames
        two = frame.sequence in self.script.second_person_frames
        return make_fused(
            frame.sequence,
            frame.timestamp,
            phone_visible=phone,
            phone_near_hand=phone,
            # A scripted phone is a call: the high-severity phone case in the W4 severity table.
            phone_interaction="calling" if phone else "none",
            person_count=2 if two else 1,
        )

    def close(self) -> None:
        return None


@dataclass
class Harness:
    client: TestClient
    settings: Settings
    script: Script
    redis: Any
    transport_calls: list[httpx.Request] = field(default_factory=list)
    manager: PipelineManager | None = None

    def wait_for(self, predicate: Callable[[], bool], timeout: float = 15.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError("condition not met in time")

    # -- auth helpers
    def register_admin(self) -> dict[str, str]:
        self.client.post(
            "/api/v1/auth/register",
            json={"username": "admin", "email": "admin@example.com", "password": PASSWORD},
        )
        return self.login("admin")

    def login(self, username: str, password: str = PASSWORD) -> dict[str, str]:
        r = self.client.post("/api/v1/auth/login", json={"username": username, "password": password})
        assert r.status_code == 200, r.text
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    def token(self, headers: dict[str, str]) -> str:
        return headers["Authorization"].removeprefix("Bearer ")

    def add_user(self, admin: dict[str, str], username: str, role: str) -> dict[str, str]:
        r = self.client.post(
            "/api/v1/users",
            headers=admin,
            json={
                "username": username,
                "email": f"{username}@example.com",
                "password": PASSWORD,
                "role": role,
            },
        )
        assert r.status_code == 201, r.text
        return self.login(username)


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": TEST_URL,
        "env": "test",
        "jwt_secret": "test-secret-test-secret-test-secret-123",
        "upload_dir": tmp_path / "uploads",
        "snapshot_dir": tmp_path / "snapshots",
        "recording_dir": tmp_path / "recordings",
        # The fake perceptor shows no face, so the framing gate would hold every live session.
        "framing_gate_enabled": False,
        "retention_scheduler": "off",
        "models_dir": tmp_path / "models",
        "rate_limit_per_minute": 10_000,
        "public_base_url": "http://testserver",
        "webhook_allow_private_targets": True,
        "max_upload_mb": 5,
    }
    base.update(overrides)
    return Settings(**base)


@pytest.fixture
def make_harness(migrated_db: str, tmp_path: Path) -> Iterator[Callable[..., Harness]]:
    clients: list[TestClient] = []

    def build(
        script: Script | None = None,
        webhook_handler: Callable[[httpx.Request], httpx.Response] | None = None,
        **settings_overrides: Any,
    ) -> Harness:
        asyncio.run(_truncate())
        script = script or Script()
        settings = make_settings(tmp_path, **settings_overrides)
        redis = fakeredis.aioredis.FakeRedis()
        calls: list[httpx.Request] = []

        def handle(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return webhook_handler(request) if webhook_handler else httpx.Response(200)

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        holder: dict[str, PipelineManager] = {}

        def factory(s: Settings, sink: EventSink, snapshots: SnapshotStore) -> PipelineManager:
            manager = PipelineManager(
                s,
                sink,
                snapshots,
                perceptor_factory=lambda _s: ScriptedPerceptor(script),
                source_factory=lambda kind, sid, fps, _s: ScriptedSource(kind, sid, fps, script),
                overlay_builder=None,
            )
            holder["m"] = manager
            return manager

        app = create_app(settings, manager_factory=factory, redis=redis, http_client=http_client)
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return Harness(client, settings, script, redis, calls, holder.get("m"))

    yield build
    for client in clients:
        client.__exit__(None, None, None)


def write_video(path: Path, frames: int = 30, fps: float = 10.0) -> Path:
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, (64, 48))
    for i in range(frames):
        image = np.full((48, 64, 3), (i * 8) % 255, dtype=np.uint8)
        writer.write(image)
    writer.release()
    return path
