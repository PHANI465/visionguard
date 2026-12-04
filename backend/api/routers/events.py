"""Anomaly events: per-session list, detail, snapshot image."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import anyio
from fastapi import APIRouter, Query
from fastapi.responses import FileResponse
from sqlalchemy import func, select

from backend.api.deps import DbDep, PageDep, StateDep, UserDep
from backend.api.errors import not_found
from backend.api.schemas import AnomalyEventOut, Page
from backend.db.models import AnomalyEventRow, Session

router = APIRouter(tags=["events"])


def snapshot_url(event_id: uuid.UUID) -> str:
    return f"/api/v1/events/{event_id}/snapshot"


def event_out(row: AnomalyEventRow) -> AnomalyEventOut:
    return AnomalyEventOut(
        id=row.id,
        session_id=row.session_id,
        timestamp=row.timestamp,
        severity=row.severity_score,
        level=row.severity_level,
        flags=row.flags,
        rule_score=row.rule_score,
        deviation_score=row.deviation_score,
        activity_label=row.activity_label,
        frame_number=row.frame_number,
        snapshot_url=snapshot_url(row.id) if row.snapshot_path else None,
        metadata=row.metadata_ or {},
    )


@router.get("/sessions/{session_id}/events", response_model=Page[AnomalyEventOut])
async def list_events(
    session_id: uuid.UUID,
    _: UserDep,
    db: DbDep,
    page: PageDep,
    level: Annotated[list[Literal["low", "medium", "high"]] | None, Query()] = None,
    flag: Annotated[str | None, Query(max_length=50)] = None,
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: Annotated[datetime | None, Query()] = None,
    sort: Annotated[Literal["timestamp", "-severity"], Query()] = "timestamp",
) -> Page[AnomalyEventOut]:
    if await db.get(Session, session_id) is None:
        raise not_found("Session")
    query = select(AnomalyEventRow).where(AnomalyEventRow.session_id == session_id)
    if level:
        query = query.where(AnomalyEventRow.severity_level.in_(level))
    if flag:
        query = query.where(AnomalyEventRow.flags.contains([flag]))
    if from_:
        query = query.where(AnomalyEventRow.timestamp >= from_)
    if to:
        query = query.where(AnomalyEventRow.timestamp < to)
    total = int((await db.execute(select(func.count()).select_from(query.subquery()))).scalar_one())
    order = (
        [AnomalyEventRow.timestamp]
        if sort == "timestamp"
        else [AnomalyEventRow.severity_score.desc(), AnomalyEventRow.timestamp]
    )
    rows = (
        await db.execute(query.order_by(*order, AnomalyEventRow.id).offset(page.offset).limit(page.page_size))
    ).scalars()
    return Page(items=[event_out(r) for r in rows], total=total, page=page.page, page_size=page.page_size)


@router.get("/events/{event_id}", response_model=AnomalyEventOut)
async def get_event(event_id: uuid.UUID, _: UserDep, db: DbDep) -> AnomalyEventOut:
    row = await db.get(AnomalyEventRow, event_id)
    if row is None:
        raise not_found("Event")
    return event_out(row)


@router.get("/events/{event_id}/snapshot")
async def get_snapshot(event_id: uuid.UUID, _: UserDep, state: StateDep, db: DbDep) -> FileResponse:
    row = await db.get(AnomalyEventRow, event_id)
    if row is None or not row.snapshot_path:
        raise not_found("Snapshot")
    path = await anyio.Path(row.snapshot_path).resolve()
    root = await anyio.Path(state.settings.snapshot_dir).resolve()
    if not path.is_relative_to(root) or not await path.is_file():
        raise not_found("Snapshot")
    return FileResponse(Path(path), media_type="image/jpeg")
