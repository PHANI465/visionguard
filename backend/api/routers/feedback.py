"""/sessions/{id}/feedback: human verdicts on live predictions (Monitor feedback panel).

Each verdict is keyed by ``item_key`` within the session, so marking an item twice
updates it. The summary turns the verdicts into per-prediction accuracy and an
activity confusion list, which is how a live test is graded without re-watching video.
"""

from __future__ import annotations

import uuid
from collections import Counter

from fastapi import APIRouter, Response
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from backend.api.deps import DbDep, MonitorDep, UserDep
from backend.api.errors import not_found
from backend.api.routers.sessions import load_session
from backend.api.schemas import (
    FeedbackConfusion,
    FeedbackIn,
    FeedbackLabelStats,
    FeedbackOut,
    FeedbackSummaryOut,
)
from backend.core.types import ActivityLabel
from backend.db.models import LabelFeedbackRow

router = APIRouter(prefix="/sessions", tags=["feedback"])


@router.put("/{session_id}/feedback", response_model=FeedbackOut)
async def put_feedback(session_id: uuid.UUID, body: FeedbackIn, user: MonitorDep, db: DbDep) -> FeedbackOut:
    """Create or replace the verdict for ``body.item_key``."""
    session = await load_session(db, session_id)
    values = body.model_dump()
    values["corrected_label"] = body.corrected_label.value if body.corrected_label else None
    insert = pg_insert(LabelFeedbackRow).values(
        id=uuid.uuid4(), session_id=session.id, user_id=user.id, **values
    )
    upsert = insert.on_conflict_do_update(
        index_elements=[LabelFeedbackRow.session_id, LabelFeedbackRow.item_key],
        set_={
            **{k: insert.excluded[k] for k in values if k != "item_key"},
            "user_id": user.id,
            "updated_at": func.now(),
        },
    ).returning(LabelFeedbackRow)
    row = (await db.execute(upsert)).scalar_one()
    await db.commit()
    return FeedbackOut.model_validate(row)


@router.delete("/{session_id}/feedback/{item_key}", status_code=204)
async def delete_feedback(session_id: uuid.UUID, item_key: str, _: MonitorDep, db: DbDep) -> Response:
    """Undo a verdict."""
    session = await load_session(db, session_id)
    result = await db.execute(
        delete(LabelFeedbackRow).where(
            LabelFeedbackRow.session_id == session.id, LabelFeedbackRow.item_key == item_key
        )
    )
    if getattr(result, "rowcount", 0) == 0:
        raise not_found("Feedback")
    await db.commit()
    return Response(status_code=204)


@router.get("/{session_id}/feedback", response_model=FeedbackSummaryOut)
async def get_feedback(session_id: uuid.UUID, _: UserDep, db: DbDep) -> FeedbackSummaryOut:
    session = await load_session(db, session_id)
    rows = list(
        (
            await db.execute(
                select(LabelFeedbackRow)
                .where(LabelFeedbackRow.session_id == session.id)
                .order_by(LabelFeedbackRow.start_at, LabelFeedbackRow.item_key)
            )
        ).scalars()
    )
    return summarize(session.id, rows)


def summarize(session_id: uuid.UUID, rows: list[LabelFeedbackRow]) -> FeedbackSummaryOut:
    verdicts: dict[tuple[str, str], Counter[str]] = {}
    confusion: Counter[tuple[str, str]] = Counter()
    for r in rows:
        verdicts.setdefault((r.kind, r.predicted), Counter())[r.verdict] += 1
        if r.kind == "activity" and r.corrected_label:
            confusion[(r.predicted, r.corrected_label)] += 1
    correct = sum(1 for r in rows if r.verdict == "correct")
    by_prediction = [
        FeedbackLabelStats.model_validate(
            {
                "kind": kind,
                "predicted": predicted,
                "correct": c["correct"],
                "wrong": c["wrong"],
                "accuracy": round(c["correct"] / (c["correct"] + c["wrong"]), 4),
            }
        )
        for (kind, predicted), c in sorted(verdicts.items())
    ]
    return FeedbackSummaryOut(
        session_id=session_id,
        total=len(rows),
        correct=correct,
        wrong=len(rows) - correct,
        accuracy=round(correct / len(rows), 4) if rows else None,
        by_prediction=by_prediction,
        confusion=[
            FeedbackConfusion(predicted=p, actual=ActivityLabel(a), count=n)
            for (p, a), n in sorted(confusion.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
        items=[FeedbackOut.model_validate(r) for r in rows],
    )
