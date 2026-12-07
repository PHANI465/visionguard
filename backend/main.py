"""FastAPI application: ``uvicorn backend.main:app``.

The lifespan builds one EventBus and one PipelineManager per process; pipeline
threads emit into the bus, which fans out to Postgres, Redis (WebSockets) and
webhooks.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import anyio
import httpx
import structlog
from fastapi import APIRouter, Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import rate_limit
from backend.api.errors import install_error_handlers
from backend.api.routers import (
    analytics,
    auth,
    config,
    events,
    feedback,
    health,
    sessions,
    uploads,
    users,
    webhooks,
    ws,
)
from backend.api.services import apply_retention, get_retention, seed_builtin_profiles
from backend.api.state import AppState, SessionManager
from backend.config import Settings, get_settings
from backend.core.protocols import EventSink, SnapshotStore
from backend.db import queries
from backend.db.engine import make_engine, make_sessionmaker
from backend.db.models import Session
from backend.events.bus import EventBus
from backend.events.snapshots import FileSnapshotStore
from backend.events.subscribers import DbWriter, RedisPublisher
from backend.events.webhooks import WebhookDispatcher
from backend.retention import scheduler as retention_scheduler

ManagerFactory = Callable[[Settings, EventSink, SnapshotStore], SessionManager]
log = structlog.get_logger()


def configure_logging(settings: Settings) -> None:
    level = logging.getLevelNamesMapping().get(settings.log_level.upper(), logging.INFO)
    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer() if settings.log_json else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
    )


def default_manager(settings: Settings, sink: EventSink, snapshots: SnapshotStore) -> SessionManager:
    from backend.pipeline.manager import PipelineManager

    return PipelineManager(settings, sink, snapshots)


async def recover_orphans(db: AsyncSession) -> int:
    """Sessions left 'active' by a previous process can't be running: close them as errors."""
    orphans = list((await db.execute(select(Session).where(Session.status == "active"))).scalars())
    for session in orphans:
        session.status = "error"
        session.ended_at = datetime.now(UTC)
        session.error_message = "Server restarted while the session was running"
        await queries.store_summary(db, session)
    await db.commit()
    return len(orphans)


def create_app(
    settings: Settings | None = None,
    *,
    manager_factory: ManagerFactory = default_manager,
    redis: Redis | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(settings.database_url)
        sessionmaker = make_sessionmaker(engine)
        redis_client = redis or Redis.from_url(settings.redis_url)
        async with sessionmaker() as db:
            await seed_builtin_profiles(db, settings.rules_dir)
            retention = await get_retention(db, settings)
            recovered = await recover_orphans(db)
        bus = EventBus(settings.event_queue_max_depth)
        holder: dict[str, SessionManager] = {}
        snapshots = FileSnapshotStore(
            settings.snapshot_dir, lambda: holder["manager"].settings.blur_faces_in_snapshots
        )
        manager = manager_factory(apply_retention(settings, retention), bus, snapshots)
        holder["manager"] = manager
        state = AppState(settings, engine, sessionmaker, redis_client, bus, manager, snapshots)
        writer = DbWriter(sessionmaker)
        dispatcher = WebhookDispatcher(settings, sessionmaker, http_client)
        bus.subscribe(writer)
        bus.subscribe(RedisPublisher(redis_client))
        bus.subscribe(dispatcher)
        await bus.start()
        await writer.start()
        app.state.vg = state
        app.state.webhooks = dispatcher
        purger = (
            asyncio.create_task(retention_scheduler(sessionmaker, redis_client, settings))
            if settings.retention_scheduler == "in_process"
            else None
        )
        log.info("visionguard_started", env=settings.env, recovered_sessions=recovered)
        try:
            yield
        finally:
            if purger is not None:
                purger.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await purger
            await anyio.to_thread.run_sync(manager.shutdown)
            await bus.stop()
            await writer.stop()
            await dispatcher.close()
            if redis is None:
                await redis_client.aclose()
            await engine.dispose()
            log.info("visionguard_stopped")

    app = FastAPI(
        title="VisionGuard API",
        version="1.0.0",
        description="Video activity monitoring and anomaly detection (contract: docs/plan/02-CONTRACTS.md)",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    install_error_handlers(app)
    api = APIRouter(prefix="/api/v1", dependencies=[Depends(rate_limit)])
    for module in (auth, users, sessions, feedback, uploads, events, analytics, config, webhooks):
        api.include_router(module.router)
    app.include_router(api)
    app.include_router(ws.router)
    app.include_router(health.router)
    return app


app = create_app()
