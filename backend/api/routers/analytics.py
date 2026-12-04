"""/analytics: summary, breakdown, trends, heatmap, compare.

Common filters: from, to, user_id, session_ids (comma-separated), rules_profile.
"""

from __future__ import annotations

import collections
import uuid
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import DbDep, UserDep, parse_uuid_list
from backend.api.errors import APIError
from backend.api.schemas import (
    ActivityBreakdownOut,
    AnalyticsSummaryOut,
    AnomalyBucket,
    AnomalyTrendOut,
    CompareItem,
    CompareOut,
    FocusPoint,
    FocusTrendOut,
    HeatCell,
    HeatmapOut,
)
from backend.db import queries
from backend.db.models import AnomalyEventRow, Session, SessionSummary, User

router = APIRouter(prefix="/analytics", tags=["analytics"])


def analytics_filter(
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: Annotated[datetime | None, Query()] = None,
    user_id: Annotated[uuid.UUID | None, Query()] = None,
    session_ids: Annotated[str | None, Query()] = None,
    rules_profile: Annotated[str | None, Query(max_length=50)] = None,
) -> queries.AnalyticsFilter:
    return queries.AnalyticsFilter(
        from_, to, user_id, parse_uuid_list(session_ids, "session_ids"), rules_profile
    )


FilterDep = Annotated[queries.AnalyticsFilter, Depends(analytics_filter)]


@router.get("/summary", response_model=AnalyticsSummaryOut)
async def summary(_: UserDep, db: DbDep, f: FilterDep) -> AnalyticsSummaryOut:
    ids = queries.session_ids_query(f)
    now = datetime.now(UTC)
    count, duration = (
        await db.execute(
            select(
                func.count(Session.id),
                func.coalesce(
                    func.sum(
                        func.extract("epoch", func.coalesce(Session.ended_at, now) - Session.started_at)
                    ),
                    0,
                ),
            ).where(Session.id.in_(ids))
        )
    ).one()
    avg_focus = (
        await db.execute(
            select(func.avg(SessionSummary.focus_score)).where(SessionSummary.session_id.in_(ids))
        )
    ).scalar_one()
    anomalies, high = (
        await db.execute(
            select(
                func.count(AnomalyEventRow.id),
                func.count(AnomalyEventRow.id).filter(AnomalyEventRow.severity_level == "high"),
            ).where(AnomalyEventRow.session_id.in_(ids))
        )
    ).one()
    seconds = await queries.activity_seconds(db, ids)
    return AnalyticsSummaryOut(
        sessions=int(count),
        total_duration_s=round(float(duration), 3),
        avg_focus_score=round(float(avg_focus), 2) if avg_focus is not None else None,
        anomaly_count=int(anomalies),
        high_severity_count=int(high),
        most_common_activity=max(seconds, key=lambda k: seconds[k]) if seconds else None,
    )


@router.get("/activity-breakdown", response_model=ActivityBreakdownOut)
async def activity_breakdown(_: UserDep, db: DbDep, f: FilterDep) -> ActivityBreakdownOut:
    seconds = await queries.activity_seconds(db, queries.session_ids_query(f))
    return ActivityBreakdownOut(seconds=seconds, fractions=queries.fractions(seconds))


@router.get("/anomaly-trend", response_model=AnomalyTrendOut)
async def anomaly_trend(
    _: UserDep, db: DbDep, f: FilterDep, granularity: Annotated[Literal["day", "hour"], Query()] = "day"
) -> AnomalyTrendOut:
    return AnomalyTrendOut(
        buckets=[AnomalyBucket(**b) for b in await queries.anomaly_trend(db, f, granularity)]
    )


@router.get("/focus-trend", response_model=FocusTrendOut)
async def focus_trend(
    _: UserDep, db: DbDep, f: FilterDep, granularity: Annotated[Literal["day", "week"], Query()] = "day"
) -> FocusTrendOut:
    return FocusTrendOut(points=[FocusPoint(**p) for p in await queries.focus_trend(db, f, granularity)])


@router.get("/distraction-heatmap", response_model=HeatmapOut)
async def distraction_heatmap(_: UserDep, db: DbDep, f: FilterDep) -> HeatmapOut:
    return HeatmapOut(cells=[HeatCell(**c) for c in await queries.distraction_heatmap(db, f)])


async def _compare_item(
    db: AsyncSession, item_id: uuid.UUID, name: str, ids: list[uuid.UUID], sessions: list[Session]
) -> CompareItem:
    seconds = await queries.activity_seconds(db, ids) if ids else {}
    stats = await queries.anomaly_stats(db, ids)
    return CompareItem(
        id=item_id,
        name=name,
        focus_score=queries.focus_score(seconds),
        activity_breakdown=queries.fractions(seconds),
        anomaly_count=sum(s.count for s in stats.values()),
        max_severity=round(max((s.max_severity for s in stats.values()), default=0.0), 4),
        total_duration_s=round(sum(queries.session_duration_s(s) for s in sessions), 3),
    )


def _session_name(session: Session) -> str:
    meta = session.metadata_ or {}
    for key in ("name", "exam_name", "student_id", "title"):
        if meta.get(key):
            return str(meta[key])
    return f"{session.started_at:%Y-%m-%d %H:%M} · {str(session.id)[:8]}"


@router.get("/compare", response_model=CompareOut)
async def compare(
    _: UserDep,
    db: DbDep,
    session_ids: Annotated[str | None, Query()] = None,
    user_ids: Annotated[str | None, Query()] = None,
    from_: Annotated[datetime | None, Query(alias="from")] = None,
    to: Annotated[datetime | None, Query()] = None,
) -> CompareOut:
    sids, uids = parse_uuid_list(session_ids, "session_ids"), parse_uuid_list(user_ids, "user_ids")
    if bool(sids) == bool(uids):
        raise APIError(422, "validation_error", "Pass exactly one of session_ids or user_ids")
    if len(sids) + len(uids) > 20:
        raise APIError(422, "validation_error", "Compare at most 20 items")
    items = []
    if sids:
        sessions = {
            s.id: s for s in (await db.execute(select(Session).where(Session.id.in_(sids)))).scalars()
        }
        for sid in sids:
            if sid in sessions:
                items.append(
                    await _compare_item(db, sid, _session_name(sessions[sid]), [sid], [sessions[sid]])
                )
    else:
        users = {u.id: u for u in (await db.execute(select(User).where(User.id.in_(uids)))).scalars()}
        query = select(Session).where(Session.user_id.in_(uids))
        if from_:
            query = query.where(Session.started_at >= from_)
        if to:
            query = query.where(Session.started_at < to)
        by_user: dict[uuid.UUID, list[Session]] = collections.defaultdict(list)
        for s in (await db.execute(query)).scalars():
            if s.user_id is not None:
                by_user[s.user_id].append(s)
        for uid in uids:
            if uid in users:
                owned = by_user.get(uid, [])
                items.append(await _compare_item(db, uid, users[uid].username, [s.id for s in owned], owned))
    return CompareOut(items=items)
