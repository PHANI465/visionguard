"""/config: rule profiles, retention/privacy, signal catalog for the rule editor."""

from __future__ import annotations

import dataclasses
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Response
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from backend.anomaly.profiles import load_builtin_profiles
from backend.api.deps import AdminDep, DbDep, StateDep, UserDep
from backend.api.errors import APIError, not_found
from backend.api.schemas import (
    ProfileListItem,
    PurgeReport,
    RetentionConfig,
    RetentionOut,
    SignalInfo,
    SignalsOut,
)
from backend.api.services import apply_retention, get_retention, put_retention
from backend.core.rules import RuleProfile
from backend.core.types import ActivityLabel, Signals
from backend.db.models import RulesProfileRow
from backend.retention import purge, read_status

router = APIRouter(prefix="/config", tags=["config"])


def _signal_type(annotation: object) -> Literal["bool", "number", "string"]:
    text = str(annotation)
    if text == "bool":
        return "bool"
    if text == "str":
        return "string"
    return "number"


async def _row(db: DbDep, name: str) -> RulesProfileRow:
    row = (await db.execute(select(RulesProfileRow).where(RulesProfileRow.name == name))).scalar_one_or_none()
    if row is None:
        raise not_found(f"Profile {name!r}")
    return row


@router.get("/profiles", response_model=list[ProfileListItem])
async def list_profiles(_: UserDep, db: DbDep) -> list[ProfileListItem]:
    rows = (await db.execute(select(RulesProfileRow).order_by(RulesProfileRow.name))).scalars()
    return [
        ProfileListItem(
            name=r.name,
            description=r.description,
            is_builtin=r.is_builtin,
            rule_count=len(r.definition["rules"]),
        )
        for r in rows
    ]


@router.post("/profiles", response_model=RuleProfile, status_code=201)
async def create_profile(body: RuleProfile, admin: AdminDep, db: DbDep) -> RuleProfile:
    db.add(
        RulesProfileRow(
            name=body.name,
            description=body.description,
            definition=body.model_dump(mode="json"),
            is_builtin=False,
            created_by=admin.id,
        )
    )
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise APIError(409, "conflict", f"Profile {body.name!r} already exists") from None
    return body


@router.get("/rules", response_model=RuleProfile)
async def get_rules(profile: Annotated[str, Query()], _: UserDep, db: DbDep) -> RuleProfile:
    return RuleProfile.model_validate((await _row(db, profile)).definition)


@router.put("/rules", response_model=RuleProfile)
async def put_rules(
    profile: Annotated[str, Query()], body: RuleProfile, _: AdminDep, db: DbDep
) -> RuleProfile:
    row = await _row(db, profile)
    if body.name != profile:
        raise APIError(422, "validation_error", "Body name must match ?profile= (renaming is not supported)")
    row.definition = body.model_dump(mode="json")
    row.description = body.description
    await db.commit()
    return body


@router.post("/profiles/{name}/reset", response_model=RuleProfile)
async def reset_profile(name: str, state: StateDep, _: AdminDep, db: DbDep) -> RuleProfile:
    builtin = load_builtin_profiles(state.settings.rules_dir).get(name)
    if builtin is None:
        raise APIError(409, "conflict", f"{name!r} is not a built-in profile")
    row = await _row(db, name)
    row.definition = builtin.model_dump(mode="json")
    row.description = builtin.description
    await db.commit()
    return builtin


@router.delete("/profiles/{name}", status_code=204)
async def delete_profile(name: str, _: AdminDep, db: DbDep) -> Response:
    row = await _row(db, name)
    if row.is_builtin:
        raise APIError(409, "conflict", "Built-in profiles can be reset but not deleted")
    await db.delete(row)
    await db.commit()
    return Response(status_code=204)


@router.get("/retention", response_model=RetentionOut)
async def read_retention(_: UserDep, state: StateDep, db: DbDep) -> RetentionOut:
    config, status = await get_retention(db, state.settings), await read_status(db)
    return RetentionOut(**config.model_dump(), **status.model_dump())


@router.post("/retention/purge", response_model=PurgeReport)
async def purge_now(
    _: AdminDep, state: StateDep, db: DbDep, dry_run: Annotated[bool, Query()] = True
) -> PurgeReport:
    """Purge what retention has expired now. ``dry_run`` (the default) only reports it."""
    return await purge(db, state.settings, dry_run=dry_run)


@router.put("/retention", response_model=RetentionConfig)
async def write_retention(body: RetentionConfig, _: AdminDep, state: StateDep, db: DbDep) -> RetentionConfig:
    await put_retention(db, body)
    state.manager.settings = apply_retention(state.manager.settings, body)
    return body


@router.get("/signals", response_model=SignalsOut)
async def signals(_: UserDep) -> SignalsOut:
    items = [SignalInfo(name=f.name, type=_signal_type(f.type)) for f in dataclasses.fields(Signals)]
    return SignalsOut(signals=items, activity_labels=[label.value for label in ActivityLabel])
