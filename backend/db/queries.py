"""Report + analytics queries (SQLAlchemy Core on Postgres).

Activity time: each activity_logs row covers the time until the next row of the
same session; gaps longer than ``ReportLimits.max_gap_s`` (pipeline stalled or
stopped) and the last row count as one nominal classification period.
"""

from __future__ import annotations

import collections
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from sqlalchemy import Select, and_, case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.types import PRODUCTIVE_LABELS, ActivityLabel, PresenceState, SeverityLevel
from backend.db.models import (
    ActivityLog,
    AnomalyEventRow,
    PersonEventRow,
    PhoneEpisodeRow,
    Session,
    SessionSummary,
)

DISTRACTION_LABELS: tuple[str, ...] = (
    ActivityLabel.PHONE_USE.value,
    ActivityLabel.LOOKING_AWAY.value,
    ActivityLabel.IDLE.value,
    ActivityLabel.ABSENT.value,
)
LEVELS: tuple[str, ...] = (SeverityLevel.LOW.value, SeverityLevel.MEDIUM.value, SeverityLevel.HIGH.value)


@dataclass(frozen=True)
class ReportLimits:
    max_gap_s: float = 5.0  # longer gaps between classifications are missing data
    nominal_period_s: float = 1.0  # duration credited to the last row / rows before a gap
    top_flags: int = 5


@dataclass(frozen=True)
class AnalyticsFilter:
    from_: datetime | None = None
    to: datetime | None = None
    user_id: uuid.UUID | None = None
    session_ids: tuple[uuid.UUID, ...] = ()
    rules_profile: str | None = None


def session_ids_query(f: AnalyticsFilter) -> Select[Any]:
    q = select(Session.id)
    if f.from_ is not None:
        q = q.where(Session.started_at >= f.from_)
    if f.to is not None:
        q = q.where(Session.started_at < f.to)
    if f.user_id is not None:
        q = q.where(Session.user_id == f.user_id)
    if f.session_ids:
        q = q.where(Session.id.in_(f.session_ids))
    if f.rules_profile:
        q = q.where(Session.rules_profile == f.rules_profile)
    return q


def _duration_expr(limits: ReportLimits) -> Any:
    nxt = func.lead(ActivityLog.timestamp).over(
        partition_by=ActivityLog.session_id, order_by=ActivityLog.timestamp
    )
    gap = func.extract("epoch", nxt - ActivityLog.timestamp)
    return case((or_(gap.is_(None), gap > limits.max_gap_s), limits.nominal_period_s), else_=gap)


def _utc(column: Any) -> Any:
    return func.timezone("UTC", column)


async def activity_seconds(
    db: AsyncSession,
    ids: Select[Any] | Sequence[uuid.UUID],
    limits: ReportLimits = ReportLimits(),
) -> dict[str, float]:
    rows = (
        select(ActivityLog.activity_label.label("label"), _duration_expr(limits).label("dur"))
        .where(ActivityLog.session_id.in_(ids))
        .subquery()
    )
    result = await db.execute(select(rows.c.label, func.sum(rows.c.dur)).group_by(rows.c.label))
    return {label: round(float(seconds), 3) for label, seconds in result.all()}


def focus_score(seconds: dict[str, float]) -> float | None:
    """100 × productive / (all except absent); 0 if absent the whole time; None without data."""
    if not seconds:
        return None
    present = sum(s for label, s in seconds.items() if label != ActivityLabel.ABSENT.value)
    if present <= 0:
        return 0.0
    productive = sum(seconds.get(label.value, 0.0) for label in PRODUCTIVE_LABELS)
    return round(100.0 * productive / present, 2)


def fractions(seconds: dict[str, float]) -> dict[str, float]:
    total = sum(seconds.values())
    return {k: round(v / total, 4) for k, v in seconds.items()} if total > 0 else {}


@dataclass(frozen=True)
class AnomalyStats:
    count: int = 0
    max_severity: float = 0.0
    avg_severity: float = 0.0


async def anomaly_stats(db: AsyncSession, session_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, AnomalyStats]:
    if not session_ids:
        return {}
    result = await db.execute(
        select(
            AnomalyEventRow.session_id,
            func.count(),
            func.max(AnomalyEventRow.severity_score),
            func.avg(AnomalyEventRow.severity_score),
        )
        .where(AnomalyEventRow.session_id.in_(session_ids))
        .group_by(AnomalyEventRow.session_id)
    )
    return {sid: AnomalyStats(int(n), float(mx or 0), float(avg or 0)) for sid, n, mx, avg in result.all()}


def session_duration_s(session: Session, now: datetime | None = None) -> float:
    end = session.ended_at or now or datetime.now(UTC)
    return max(0.0, (end - session.started_at).total_seconds())


async def compute_summary(
    db: AsyncSession, session: Session, limits: ReportLimits = ReportLimits()
) -> dict[str, Any]:
    """SessionSummary field values (not persisted)."""
    seconds = await activity_seconds(db, [session.id], limits)
    by_level = dict.fromkeys(LEVELS, 0)
    level_rows = await db.execute(
        select(AnomalyEventRow.severity_level, func.count())
        .where(AnomalyEventRow.session_id == session.id)
        .group_by(AnomalyEventRow.severity_level)
    )
    for level, count in level_rows.all():
        by_level[level] = int(count)
    stats = (await anomaly_stats(db, [session.id])).get(session.id, AnomalyStats())
    flag = func.unnest(AnomalyEventRow.flags).label("flag")
    flags_sub = select(flag).where(AnomalyEventRow.session_id == session.id).subquery()
    flag_rows = await db.execute(
        select(flags_sub.c.flag, func.count())
        .group_by(flags_sub.c.flag)
        .order_by(func.count().desc(), flags_sub.c.flag)
        .limit(limits.top_flags)
    )
    people = await people_report(db, session)
    return {
        "session_id": session.id,
        "people_count": len(people.people),
        "phone_seconds": round(sum(p["phone_s"] for p in people.people), 3),
        "phone_episode_count": sum(p["phone_episodes"] for p in people.people),
        "total_duration_s": round(session_duration_s(session), 3),
        "activity_breakdown": fractions(seconds),
        "activity_seconds": seconds,
        "anomaly_count": stats.count,
        "anomaly_count_by_level": by_level,
        "max_severity": round(stats.max_severity, 4),
        "avg_severity": round(stats.avg_severity, 4),
        "focus_score": focus_score(seconds),
        "top_flags": [{"flag": f, "count": int(c)} for f, c in flag_rows.all()],
        "generated_at": datetime.now(UTC),
    }


async def store_summary(db: AsyncSession, session: Session) -> SessionSummary:
    values = await compute_summary(db, session)
    existing = (
        await db.execute(select(SessionSummary).where(SessionSummary.session_id == session.id))
    ).scalar_one_or_none()
    if existing is None:
        existing = SessionSummary(**values)
        db.add(existing)
    else:
        for key, value in values.items():
            setattr(existing, key, value)
    await db.flush()
    return existing


# --------------------------------------------------------------------------- timeline


@dataclass
class Segment:
    start: datetime
    end: datetime
    label: str
    confidences: list[float]
    frame_number: int | None = None  # first activity row's frame: the live feed's item key


async def timeline_segments(
    db: AsyncSession, session_id: uuid.UUID, limits: ReportLimits = ReportLimits()
) -> list[dict[str, Any]]:
    rows = (
        await db.execute(
            select(
                ActivityLog.timestamp,
                ActivityLog.activity_label,
                ActivityLog.confidence,
                ActivityLog.frame_number,
            )
            .where(ActivityLog.session_id == session_id)
            .order_by(ActivityLog.timestamp)
        )
    ).all()
    segments: list[Segment] = []
    nominal = timedelta(seconds=limits.nominal_period_s)
    for i, (ts, label, confidence, frame) in enumerate(rows):
        end: datetime = ts + nominal
        if i + 1 < len(rows):
            nxt: datetime = rows[i + 1][0]
            if (nxt - ts).total_seconds() <= limits.max_gap_s:
                end = nxt
        current = segments[-1] if segments else None
        if current is not None and current.label == label and current.end >= ts:
            current.end = end
            current.confidences.append(confidence)
        else:
            segments.append(Segment(ts, end, label, [confidence], frame))
    return [
        {
            "start": s.start,
            "end": s.end,
            "label": s.label,
            "confidence": round(sum(s.confidences) / len(s.confidences), 4),
            "frame_number": s.frame_number,
        }
        for s in segments
    ]


# --------------------------------------------------------------------------- people (W3)


@dataclass(frozen=True)
class PeopleReport:
    people: list[dict[str, Any]]
    intervals: list[dict[str, Any]]


def _episode_seconds(row: PhoneEpisodeRow, end: datetime) -> float:
    """Ended episodes use their reported duration; open ones run to ``end`` (now, or the session end)."""
    if row.ended_at is not None:
        return row.duration_s
    return max(row.duration_s, (end - row.started_at).total_seconds())


async def people_report(db: AsyncSession, session: Session, now: datetime | None = None) -> PeopleReport:
    """Per-person presence intervals and totals, derived from person_events + phone_episodes.

    Each event carries the person's state *after* it, so intervals are the run-length of
    ``state`` per person. A person's last interval closes at the session end (or ``now``
    while active). Time before a person's first event is not attributed to them. Several
    events in the same instant collapse to the last state, so there are no zero-length intervals.
    """
    end = session.ended_at or now or datetime.now(UTC)
    rows = (
        await db.execute(
            select(PersonEventRow)
            .where(PersonEventRow.session_id == session.id)
            .order_by(PersonEventRow.person_id, PersonEventRow.timestamp, PersonEventRow.frame_number)
        )
    ).scalars()
    episodes = (
        await db.execute(select(PhoneEpisodeRow).where(PhoneEpisodeRow.session_id == session.id))
    ).scalars()
    phone_s: dict[int, float] = collections.defaultdict(float)
    phone_n: dict[int, int] = collections.defaultdict(int)
    for episode in episodes:
        phone_s[episode.person_id] += _episode_seconds(episode, end)
        phone_n[episode.person_id] += 1

    by_person: dict[int, list[PersonEventRow]] = collections.defaultdict(list)
    for row in rows:
        by_person[row.person_id].append(row)
    people: list[dict[str, Any]] = []
    intervals: list[dict[str, Any]] = []
    for person_id in sorted(by_person.keys() | phone_s.keys()):
        events = by_person.get(person_id, [])
        totals = dict.fromkeys((s.value for s in PresenceState), 0.0)
        seat: int | None = None
        own: list[dict[str, Any]] = []
        for event in events:
            seat = event.seat if event.seat is not None else seat
            if own and own[-1]["start"] == event.timestamp:
                # A second change in the same instant replaces the zero-length interval; if that
                # restores the earlier state, the earlier interval simply continues.
                own[-1]["state"] = event.state
                if len(own) > 1 and own[-2]["state"] == event.state:
                    own.pop()
                    own[-1]["end"] = end
                continue
            if own and own[-1]["state"] == event.state:
                continue
            if own:
                own[-1]["end"] = event.timestamp
            own.append({"person_id": person_id, "state": event.state, "start": event.timestamp, "end": end})
        for interval in own:
            interval["end"] = max(interval["end"], interval["start"])
            totals[interval["state"]] += (interval["end"] - interval["start"]).total_seconds()
        intervals.extend(own)
        last = events[-1] if events else None
        visible_at_end = last is not None and last.state != PresenceState.ABSENT.value
        people.append(
            {
                "person_id": person_id,
                "label": f"P{person_id}",
                "seat": seat,
                "is_primary": bool(last and last.is_primary),
                "first_seen": events[0].timestamp if events else None,
                "last_seen": end if visible_at_end else (last.timestamp if last else None),
                "present_s": round(totals[PresenceState.PRESENT.value], 3),
                "away_s": round(totals[PresenceState.AWAY.value], 3),
                "absent_s": round(totals[PresenceState.ABSENT.value], 3),
                "departures": sum(1 for e in events if e.event == "left"),
                "phone_s": round(phone_s[person_id], 3),
                "phone_episodes": phone_n[person_id],
            }
        )
    intervals.sort(key=lambda i: (i["start"], i["person_id"]))
    return PeopleReport(people, intervals)


# --------------------------------------------------------------------------- analytics


async def anomaly_trend(
    db: AsyncSession, f: AnalyticsFilter, granularity: Literal["day", "hour"]
) -> list[dict[str, Any]]:
    bucket = func.date_trunc(granularity, _utc(AnomalyEventRow.timestamp)).label("bucket")
    result = await db.execute(
        select(bucket, AnomalyEventRow.severity_level, func.count())
        .where(AnomalyEventRow.session_id.in_(session_ids_query(f)))
        .group_by(bucket, AnomalyEventRow.severity_level)
        .order_by(bucket)
    )
    buckets: dict[datetime, dict[str, int]] = collections.OrderedDict()
    for start, level, count in result.all():
        buckets.setdefault(start.replace(tzinfo=UTC), dict.fromkeys(LEVELS, 0))[level] = int(count)
    return [{"bucket_start": k, **v} for k, v in buckets.items()]


async def focus_trend(
    db: AsyncSession, f: AnalyticsFilter, granularity: Literal["day", "week"]
) -> list[dict[str, Any]]:
    bucket = func.date_trunc(granularity, _utc(Session.started_at)).label("bucket")
    result = await db.execute(
        select(bucket, func.avg(SessionSummary.focus_score), func.count(Session.id))
        .join(SessionSummary, SessionSummary.session_id == Session.id, isouter=True)
        .where(Session.id.in_(session_ids_query(f)))
        .group_by(bucket)
        .order_by(bucket)
    )
    return [
        {
            "bucket_start": start.replace(tzinfo=UTC),
            "avg_focus_score": round(float(avg), 2) if avg is not None else None,
            "sessions": int(n),
        }
        for start, avg, n in result.all()
    ]


async def distraction_heatmap(db: AsyncSession, f: AnalyticsFilter) -> list[dict[str, int]]:
    """Mon=0..Sun=6 × hour (UTC): transitions into a distraction label + anomaly events."""
    ids = session_ids_query(f)
    prev = func.lag(ActivityLog.activity_label).over(
        partition_by=ActivityLog.session_id, order_by=ActivityLog.timestamp
    )
    rows = (
        select(
            ActivityLog.timestamp.label("ts"), ActivityLog.activity_label.label("label"), prev.label("prev")
        )
        .where(ActivityLog.session_id.in_(ids))
        .subquery()
    )
    counts: collections.Counter[tuple[int, int]] = collections.Counter()

    def _cells(ts: Any) -> tuple[Any, Any]:
        return (func.extract("isodow", _utc(ts)) - 1).label("wd"), func.extract("hour", _utc(ts)).label("hr")

    wd, hr = _cells(rows.c.ts)
    transitions = await db.execute(
        select(wd, hr, func.count())
        .where(
            and_(
                rows.c.label.in_(DISTRACTION_LABELS),
                or_(rows.c.prev.is_(None), rows.c.prev != rows.c.label),
            )
        )
        .group_by(wd, hr)
    )
    for w, h, n in transitions.all():
        counts[(int(w), int(h))] += int(n)
    wd2, hr2 = _cells(AnomalyEventRow.timestamp)
    events = await db.execute(
        select(wd2, hr2, func.count()).where(AnomalyEventRow.session_id.in_(ids)).group_by(wd2, hr2)
    )
    for w, h, n in events.all():
        counts[(int(w), int(h))] += int(n)
    return [{"weekday": w, "hour": h, "count": n} for (w, h), n in sorted(counts.items())]
