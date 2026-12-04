"""/auth: register (first user = admin), login, rotating refresh, logout, me, config."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, Response
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.deps import DbDep, StateDep, UserDep, auth_rate_limit
from backend.api.errors import APIError, forbidden, unauthorized
from backend.api.schemas import AuthConfigOut, LoginIn, RefreshIn, RegisterIn, TokenOut, UserOut
from backend.api.security import create_token, decode_token, encode_token, hash_password, verify_password
from backend.api.state import AppState
from backend.db.models import RefreshToken, User

router = APIRouter(prefix="/auth", tags=["auth"])
# Constant-time-ish login: verify against a real hash even when the user doesn't exist.
_DUMMY_HASH = hash_password("dummy-password-for-timing")


async def user_count(db: AsyncSession) -> int:
    return int((await db.execute(select(func.count()).select_from(User))).scalar_one())


async def issue_tokens(state: AppState, db: AsyncSession, user: User) -> TokenOut:
    access = create_token(state.settings, user.id, "access")
    refresh = create_token(state.settings, user.id, "refresh")
    db.add(RefreshToken(jti=refresh.jti, user_id=user.id, expires_at=refresh.expires_at))
    await db.commit()
    return TokenOut(
        access_token=encode_token(state.settings, access),
        refresh_token=encode_token(state.settings, refresh),
        expires_in=state.settings.access_token_expire_minutes * 60,
    )


@router.get("/config", response_model=AuthConfigOut)
async def auth_config(state: StateDep, db: DbDep) -> AuthConfigOut:
    needs_admin = await user_count(db) == 0
    return AuthConfigOut(
        allow_registration=needs_admin or state.settings.allow_public_registration, needs_admin=needs_admin
    )


@router.post("/register", response_model=UserOut, status_code=201, dependencies=[Depends(auth_rate_limit)])
async def register(body: RegisterIn, state: StateDep, db: DbDep) -> User:
    # Serialize first-user bootstrap so two concurrent registrations can't both become admin.
    await db.execute(select(func.pg_advisory_xact_lock(0x5649_5347)))
    first = await user_count(db) == 0
    if not first and not state.settings.allow_public_registration:
        raise forbidden("Registration is closed; ask an admin for an account")
    user = User(
        username=body.username,
        email=body.email.lower(),
        password_hash=hash_password(body.password),
        role="admin" if first else "viewer",
    )
    db.add(user)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        raise APIError(409, "conflict", "Username or email already registered") from None
    await db.refresh(user)
    return user


@router.post("/login", response_model=TokenOut, dependencies=[Depends(auth_rate_limit)])
async def login(body: LoginIn, state: StateDep, db: DbDep) -> TokenOut:
    ident = body.username.strip()
    user = (
        await db.execute(select(User).where(or_(User.username == ident, User.email == ident.lower())))
    ).scalar_one_or_none()
    ok = verify_password(body.password, user.password_hash if user else _DUMMY_HASH)
    if user is None or not ok or not user.is_active:
        raise unauthorized("Invalid username or password")
    return await issue_tokens(state, db, user)


@router.post("/refresh", response_model=TokenOut, dependencies=[Depends(auth_rate_limit)])
async def refresh(body: RefreshIn, state: StateDep, db: DbDep) -> TokenOut:
    claims = decode_token(state.settings, body.refresh_token, "refresh")
    if claims is None:
        raise unauthorized("Invalid refresh token")
    stored = await db.get(RefreshToken, claims.jti, with_for_update=True)
    now = datetime.now(UTC)
    if stored is None or stored.revoked_at is not None or stored.expires_at <= now:
        if stored is not None and stored.revoked_at is not None:
            # Reuse of a rotated token: assume theft, revoke every token of this user.
            await _revoke_all(db, stored.user_id, now)
            await db.commit()
        raise unauthorized("Refresh token revoked or expired")
    user = await db.get(User, claims.user_id)
    if user is None or not user.is_active:
        raise unauthorized("User inactive")
    stored.revoked_at = now
    return await issue_tokens(state, db, user)


@router.post("/logout", status_code=204)
async def logout(body: RefreshIn, state: StateDep, db: DbDep) -> Response:
    claims = decode_token(state.settings, body.refresh_token, "refresh")
    if claims is not None:
        stored = await db.get(RefreshToken, claims.jti)
        if stored is not None and stored.revoked_at is None:
            stored.revoked_at = datetime.now(UTC)
            await db.commit()
    return Response(status_code=204)


@router.get("/me", response_model=UserOut)
async def me(user: UserDep) -> User:
    return user


async def _revoke_all(db: AsyncSession, user_id: object, now: datetime) -> None:
    tokens = (
        await db.execute(
            select(RefreshToken).where(RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None))
        )
    ).scalars()
    for token in tokens:
        token.revoked_at = now
