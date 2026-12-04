"""/users: admin CRUD + a directory any role can read."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Response
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from backend.api.deps import AdminDep, DbDep, PageDep, UserDep
from backend.api.errors import APIError, not_found
from backend.api.schemas import Page, UserCreateIn, UserDirectoryItem, UserOut, UserPatchIn
from backend.api.security import hash_password
from backend.db.models import User

router = APIRouter(prefix="/users", tags=["users"])


@router.get("", response_model=Page[UserOut])
async def list_users(_: AdminDep, db: DbDep, page: PageDep) -> Page[UserOut]:
    total = int((await db.execute(select(func.count()).select_from(User))).scalar_one())
    users = (
        await db.execute(
            select(User).order_by(User.created_at, User.username).offset(page.offset).limit(page.page_size)
        )
    ).scalars()
    return Page(
        items=[UserOut.model_validate(u) for u in users],
        total=total,
        page=page.page,
        page_size=page.page_size,
    )


@router.get("/directory", response_model=list[UserDirectoryItem])
async def directory(_: UserDep, db: DbDep) -> list[UserDirectoryItem]:
    rows = await db.execute(select(User.id, User.username).order_by(User.username))
    return [UserDirectoryItem(id=i, username=n) for i, n in rows.all()]


@router.post("", response_model=UserOut, status_code=201)
async def create_user(body: UserCreateIn, _: AdminDep, db: DbDep) -> User:
    user = User(
        username=body.username,
        email=body.email.lower(),
        password_hash=hash_password(body.password),
        role=body.role,
    )
    db.add(user)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise APIError(409, "conflict", "Username or email already registered") from None
    await db.refresh(user)
    return user


@router.patch("/{user_id}", response_model=UserOut)
async def patch_user(user_id: uuid.UUID, body: UserPatchIn, admin: AdminDep, db: DbDep) -> User:
    user = await db.get(User, user_id)
    if user is None:
        raise not_found("User")
    demoting_self = user.id == admin.id and (
        (body.role is not None and body.role != "admin") or body.is_active is False
    )
    if demoting_self:
        raise APIError(409, "conflict", "Admins cannot demote or deactivate themselves")
    if body.role is not None:
        user.role = body.role
    if body.is_active is not None:
        user.is_active = body.is_active
    if body.password is not None:
        user.password_hash = hash_password(body.password)
    await db.commit()
    await db.refresh(user)
    return user


@router.delete("/{user_id}", status_code=204)
async def delete_user(user_id: uuid.UUID, admin: AdminDep, db: DbDep) -> Response:
    if user_id == admin.id:
        raise APIError(409, "conflict", "Admins cannot delete themselves")
    user = await db.get(User, user_id)
    if user is None:
        raise not_found("User")
    await db.delete(user)
    await db.commit()
    return Response(status_code=204)
