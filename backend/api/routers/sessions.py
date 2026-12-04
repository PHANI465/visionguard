"""/sessions: create (starts the pipeline), list/filter, detail, stop, delete, timeline, report, preview."""

from __future__ import annotations

import asyncio
import shutil
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

import anyio
import cv2
import structlog
from fastapi import APIRouter, Query, Response
from fastapi.responses import StreamingResponse
from sqlalchemy import Select, exists, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import AdminDep, DbDep, MonitorDep, PageDep, StateDep, UserDep, user_from_token
from backend.api.errors import APIError, not_found, unauthorized
from backend.api.schemas import (
    Page,
    SessionCreateIn,
    SessionOut,
    SessionPatchIn,
    SessionSummaryOut,
    TimelineAnomaly,
    TimelineOut,
    TimelineSegment,
)
from backend.api.services import get_profile
from backend.api.state import AppState
from backend.core.events import SessionLifecycleEvent
from backend.core.protocols import SourceError
from backend.core.types import SourceType
from backend.db import queries
from backend.db.models import AnomalyEventRow, Session, SessionSummary, Upload
from backend.pipeline.manager import CapacityError

router = APIRouter(prefix="/sessions", tags=["sessions"])
log = structlog.get_logger()
SortKey = Literal["-started_at", "started_at", "-focus_score", "-anomaly_count"]
PREVIEW_SOURCES = {SourceType.WEBCAM.value, SourceType.RTSP.value, SourceType.FILE.value}


def _ws_base(state: AppState) -> str:
    base = state.settings.public_base_url.rstrip("/")
    return "wss://" + base[8:] if base.startswith("https://") else "ws://" + base.removeprefix("http://")


SessionStatus = Literal["active", "completed", "error"]
_STATUSES: tuple[SessionStatus, ...] = ("active", "completed", "error")


def _status(value: str) -> SessionStatus:
    for status in _STATUSES:
        if value == status:
            return status
    raise ValueError(f"unexpected session status {value!r}")


def session_out(
    state: AppState,
    session: Session,
    stats: queries.AnomalyStats,
    focus: float | None,
    summary: SessionSummary | None,
) -> SessionOut:
    ws = _ws_base(state)
    return SessionOut(
        id=session.id,
        user_id=session.user_id,
        source_type=SourceType(session.source_type),
        source_id=session.source_id,
        rules_profile=session.rules_profile,
        target_fps=session.target_fps,
        status=_status(session.status),
        started_at=session.started_at,
        ended_at=session.ended_at,
        total_frames=session.total_frames,
        notes=session.notes,
        error_message=session.error_message,
        metadata=session.metadata_ or {},
        websocket_url=f"{ws}/ws/session/{session.id}",
        ingest_url=f"{ws}/ws/ingest/{session.id}"
        if session.source_type == SourceType.BROWSER.value
        else None,
        duration_s=round(queries.session_duration_s(session), 3),
        focus_score=summary.focus_score if summary is not None else focus,
        anomaly_count=summary.anomaly_count if summary is not None else stats.count,
        max_severity=summary.max_severity if summary is not None else round(stats.max_severity, 4),
        summary=summary_out(summary) if summary is not None else None,
    )


def summary_out(summary: SessionSummary) -> SessionSummaryOut:
    return SessionSummaryOut(
        session_id=summary.session_id,
        total_duration_s=summary.total_duration_s,
        activity_breakdown=summary.activity_breakdown,
        activity_seconds=summary.activity_seconds,
        anomaly_count=summary.anomaly_count,
        anomaly_count_by_level=summary.anomaly_count_by_level,
        max_severity=summary.max_severity,
        avg_severity=summary.avg_severity,
        focus_score=summary.focus_score,
        top_flags=summary.top_flags,
        generated_at=summary.generated_at,
    )


async def render_sessions(state: AppState, db: AsyncSession, sessions: list[Session]) -> list[SessionOut]:
    ids = [s.id for s in sessions]
    stats = await queries.anomaly_stats(db, ids)
    summaries = {
        s.session_id: s
        for s in (
            await db.execute(select(SessionSummary).where(SessionSummary.session_id.in_(ids)))
        ).scalars()
    }
    out = []
    for s in sessions:
        focus = None
        if s.id not in summaries:
            focus = queries.focus_score(await queries.activity_seconds(db, [s.id]))
        out.append(session_out(state, s, stats.get(s.id, queries.AnomalyStats()), focus, summaries.get(s.id)))
    return out


async def load_session(db: AsyncSession, session_id: uuid.UUID) -> Session:
    session = await db.get(Session, session_id)
    if session is None:
        raise not_found("Session")
    return session


async def finish_session(
    state: AppState, db: AsyncSession, session: Session, status: str, message: str | None
) -> None:
    """Mark ended + store the summary. Idempotent."""
    if session.status == "active":
        session.status = status
        session.ended_at = datetime.now(UTC)
        session.error_message = message if status == "error" else session.error_message
    await queries.store_summary(db, session)
    await db.commit()


@router.post("", response_model=SessionOut, status_code=201)
async def create_session(body: SessionCreateIn, user: MonitorDep, state: StateDep, db: DbDep) -> SessionOut:
    profile = await get_profile(db, body.rules_profile)
    if profile is None:
        raise APIError(422, "unknown_profile", f"Rule profile {body.rules_profile!r} does not exist")
    source_id = body.source_id
    if body.source_type == SourceType.FILE:
        try:
            upload = await db.get(Upload, uuid.UUID(body.source_id))
        except ValueError:
            upload = None
        if upload is None:
            raise APIError(422, "unknown_upload", "source_id must be an upload_id from POST /uploads")
    elif body.source_type == SourceType.BROWSER:
        source_id = "browser"
    if len(state.manager.active_ids()) >= state.settings.max_concurrent_sessions:
        raise APIError(409, "capacity", "Maximum number of concurrent sessions reached")

    session = Session(
        user_id=user.id,
        source_type=body.source_type.value,
        source_id=source_id,
        rules_profile=body.rules_profile,
        target_fps=body.target_fps,
        status="active",
        metadata_=body.metadata,
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)
    try:
        await anyio.to_thread.run_sync(
            state.manager.start, session.id, body.source_type, source_id, body.target_fps, profile
        )
    except CapacityError:
        await db.delete(session)
        await db.commit()
        raise APIError(409, "capacity", "Maximum number of concurrent sessions reached") from None
    except SourceError as exc:
        session.status, session.ended_at, session.error_message = "error", datetime.now(UTC), str(exc)
        await db.commit()
        raise APIError(422, "source_error", str(exc)) from None
    log.info("session_started", session_id=str(session.id), source=body.source_type.value, user=user.username)
    return (await render_sessions(state, db, [session]))[0]


def _list_query(
    status: str | None,
    from_: datetime | None,
    to: datetime | None,
    q: str | None,
    min_anomalies: int | None,
    user_id: uuid.UUID | None,
    sort: SortKey,
) -> Select[Any]:
    counts = (
        select(AnomalyEventRow.session_id, func.count().label("n"))
        .group_by(AnomalyEventRow.session_id)
        .subquery()
    )
    query = (
        select(Session)
        .outerjoin(counts, counts.c.session_id == Session.id)
        .outerjoin(SessionSummary, SessionSummary.session_id == Session.id)
    )
    if status:
        query = query.where(Session.status == status)
    if from_:
        query = query.where(Session.started_at >= from_)
    if to:
        query = query.where(Session.started_at < to)
    if user_id:
        query = query.where(Session.user_id == user_id)
    if min_anomalies:
        query = query.where(func.coalesce(counts.c.n, 0) >= min_anomalies)
    if q:
        kv = func.jsonb_each_text(Session.metadata_).table_valued("key", "value").alias("kv")
        query = query.where(exists(select(1).select_from(kv).where(kv.c.value.ilike(f"%{q}%"))))
    orders: dict[str, list[Any]] = {
        "-started_at": [Session.started_at.desc()],
        "started_at": [Session.started_at.asc()],
        "-focus_score": [SessionSummary.focus_score.desc().nulls_last(), Session.started_at.desc()],
        "-anomaly_count": [func.coalesce(counts.c.n, 0).desc(), Session.started_at.desc()],
    }
    return query.order_by(*orders[sort], Session.id)


@router.get("", response_model=Page[SessionOut])
async def list_sessions(
    _: UserDep,
    state: StateDep,
    db: DbDep,
    page: PageDep,
    status: Annotated[Literal["active", "completed", "error"] | None, Query()] = None,
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: Annotated[datetime | None, Query()] = None,
    q: Annotated[str | None, Query(max_length=100)] = None,
    min_anomalies: Annotated[int | None, Query(ge=0)] = None,
    user_id: Annotated[uuid.UUID | None, Query()] = None,
    sort: Annotated[SortKey, Query()] = "-started_at",
) -> Page[SessionOut]:
    query = _list_query(status, from_, to, q, min_anomalies, user_id, sort)
    total = int((await db.execute(select(func.count()).select_from(query.subquery()))).scalar_one())
    sessions = list((await db.execute(query.offset(page.offset).limit(page.page_size))).scalars())
    return Page(
        items=await render_sessions(state, db, sessions),
        total=total,
        page=page.page,
        page_size=page.page_size,
    )


@router.get("/{session_id}", response_model=SessionOut)
async def get_session(session_id: uuid.UUID, _: UserDep, state: StateDep, db: DbDep) -> SessionOut:
    return (await render_sessions(state, db, [await load_session(db, session_id)]))[0]


@router.patch("/{session_id}", response_model=SessionOut)
async def patch_session(
    session_id: uuid.UUID, body: SessionPatchIn, _: MonitorDep, state: StateDep, db: DbDep
) -> SessionOut:
    session = await load_session(db, session_id)
    if body.notes is not None:
        session.notes = body.notes
    if body.metadata is not None:
        session.metadata_ = body.metadata
    await db.commit()
    if body.status == "completed" and session.status == "active":
        runner = state.manager.get(session.id)
        if runner is not None and runner.is_alive():
            await anyio.to_thread.run_sync(state.manager.stop, session.id)
            await state.bus.drain()  # the runner's "ended" event updates the row via DbWriter
            await db.refresh(session)
        if session.status == "active":  # runner already gone (e.g. server restart)
            await finish_session(state, db, session, "completed", None)
            await state.bus.publish(
                SessionLifecycleEvent(
                    session_id=session.id,
                    event="ended",
                    status="completed",
                    total_frames=session.total_frames,
                )
            )
    return (await render_sessions(state, db, [session]))[0]


@router.delete("/{session_id}", status_code=204)
async def delete_session(session_id: uuid.UUID, _: AdminDep, state: StateDep, db: DbDep) -> Response:
    session = await load_session(db, session_id)
    runner = state.manager.get(session.id)
    if runner is not None and runner.is_alive():
        await anyio.to_thread.run_sync(state.manager.stop, session.id)
        await state.bus.drain()
    await db.delete(session)
    await db.commit()
    snapshot_dir = state.settings.snapshot_dir / str(session_id)
    await anyio.to_thread.run_sync(lambda: shutil.rmtree(snapshot_dir, ignore_errors=True))
    return Response(status_code=204)


@router.get("/{session_id}/timeline", response_model=TimelineOut)
async def timeline(session_id: uuid.UUID, _: UserDep, db: DbDep) -> TimelineOut:
    session = await load_session(db, session_id)
    segments = await queries.timeline_segments(db, session.id)
    anomalies = (
        await db.execute(
            select(AnomalyEventRow)
            .where(AnomalyEventRow.session_id == session.id)
            .order_by(AnomalyEventRow.timestamp)
        )
    ).scalars()
    return TimelineOut(
        session_id=session.id,
        started_at=session.started_at,
        ended_at=session.ended_at,
        segments=[TimelineSegment(**s) for s in segments],
        anomalies=[
            TimelineAnomaly(
                id=a.id,
                timestamp=a.timestamp,
                severity=a.severity_score,
                level=a.severity_level,
                flags=a.flags,
            )
            for a in anomalies
        ],
    )


@router.get("/{session_id}/report", response_model=SessionSummaryOut)
async def report(
    session_id: uuid.UUID, _: UserDep, db: DbDep, live: Annotated[bool, Query()] = False
) -> SessionSummaryOut:
    session = await load_session(db, session_id)
    stored = (
        await db.execute(select(SessionSummary).where(SessionSummary.session_id == session.id))
    ).scalar_one_or_none()
    if stored is not None and session.status != "active":
        return summary_out(stored)
    if session.status == "active" and not live:
        raise APIError(404, "not_ready", "Report is generated when the session ends; use ?live=true")
    values: dict[str, Any] = await queries.compute_summary(db, session)
    return SessionSummaryOut(**values)


@router.get("/{session_id}/preview.mjpg")
async def preview(
    session_id: uuid.UUID, state: StateDep, db: DbDep, token: Annotated[str | None, Query()] = None
) -> StreamingResponse:
    if await user_from_token(state, db, token) is None:
        raise unauthorized("Invalid or expired token")
    session = await load_session(db, session_id)
    if session.source_type not in PREVIEW_SOURCES:
        raise APIError(409, "no_preview", "Preview is only available for webcam, RTSP and file sources")
    runner = state.manager.get(session.id)
    if runner is None or not runner.is_alive():
        raise APIError(409, "not_running", "Session pipeline is not running")
    period = 1.0 / max(session.target_fps, 1.0)
    return StreamingResponse(_mjpeg(runner, period), media_type="multipart/x-mixed-replace; boundary=frame")


async def _mjpeg(runner: Any, period: float) -> AsyncIterator[bytes]:
    from backend.perception.draw import draw_overlay

    last_id = None
    while runner.is_alive():
        latest = runner.latest_frame()
        if latest is not None and id(latest) != last_id:
            last_id = id(latest)
            image, fused = latest
            severity = runner.stats.last_anomaly.score if runner.stats.last_anomaly else 0.0
            drawn = draw_overlay(image, fused, severity)
            ok, jpeg = cv2.imencode(
                ".jpg", cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75]
            )
            if ok:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
        await asyncio.sleep(period)
