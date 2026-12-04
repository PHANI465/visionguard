"""FastAPI dependencies: state, DB session, auth, roles, pagination, rate limiting."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated

import structlog
from fastapi import Depends, Query, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from redis.exceptions import RedisError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.api.errors import APIError, forbidden, unauthorized
from backend.api.security import decode_token
from backend.api.state import AppState
from backend.db.models import User

log = structlog.get_logger()
ROLE_RANK = {"viewer": 0, "monitor": 1, "admin": 2}
_bearer = HTTPBearer(auto_error=False)


def get_state(request: Request) -> AppState:
    state: AppState = request.app.state.vg
    return state


StateDep = Annotated[AppState, Depends(get_state)]


async def get_db(state: StateDep) -> AsyncIterator[AsyncSession]:
    async with state.sessionmaker() as session:
        yield session


DbDep = Annotated[AsyncSession, Depends(get_db)]


async def user_from_token(state: AppState, db: AsyncSession, token: str | None) -> User | None:
    if not token:
        return None
    claims = decode_token(state.settings, token, "access")
    if claims is None:
        return None
    user = await db.get(User, claims.user_id)
    return user if user is not None and user.is_active else None


async def current_user(
    state: StateDep,
    db: DbDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> User:
    user = await user_from_token(state, db, credentials.credentials if credentials else None)
    if user is None:
        raise unauthorized("Invalid or expired token")
    return user


UserDep = Annotated[User, Depends(current_user)]


def has_role(user: User, minimum: str) -> bool:
    return ROLE_RANK.get(user.role, -1) >= ROLE_RANK[minimum]


def require_role(minimum: str) -> Callable[[User], Awaitable[User]]:
    async def _check(user: UserDep) -> User:
        if not has_role(user, minimum):
            raise forbidden(f"Requires role {minimum}")
        return user

    return _check


MonitorDep = Annotated[User, Depends(require_role("monitor"))]
AdminDep = Annotated[User, Depends(require_role("admin"))]


@dataclass(frozen=True)
class Pagination:
    page: int
    page_size: int

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size


def pagination(
    page: Annotated[int, Query(ge=1)] = 1, page_size: Annotated[int, Query(ge=1, le=100)] = 20
) -> Pagination:
    return Pagination(page, page_size)


PageDep = Annotated[Pagination, Depends(pagination)]


@dataclass(frozen=True)
class RateLimits:
    window_s: int = 60
    auth_per_window: int = 10  # login/register/refresh per client IP


async def _hit(state: AppState, key: str, limit: int, window: int) -> None:
    """Count a request in a window that starts at the client's first hit.

    A clock-aligned bucket would reset mid-burst at the minute boundary (and allow 2x the
    limit across it), so the window is anchored by SET NX + EX and only INCR'd afterwards.
    The pipeline is a MULTI transaction, so the key cannot expire between the two.
    """
    redis_key = f"vg:rl:{key}"
    try:
        pipe = state.redis.pipeline()
        pipe.set(redis_key, 0, ex=window, nx=True)
        pipe.incr(redis_key)
        pipe.ttl(redis_key)
        _, count, ttl = await pipe.execute()
    except RedisError:
        log.warning("rate_limit_unavailable", key=key)  # fail open: Redis outage must not lock users out
        return
    if int(count) > limit:
        retry = int(ttl) if int(ttl) > 0 else window
        raise APIError(429, "rate_limited", "Too many requests", {"Retry-After": str(retry)})


def _client(request: Request) -> str:
    return request.client.host if request.client else "unknown"


async def rate_limit(request: Request, state: StateDep) -> None:
    """Global per-client limit (Settings.rate_limit_per_minute)."""
    await _hit(state, f"ip:{_client(request)}", state.settings.rate_limit_per_minute, RateLimits.window_s)


async def auth_rate_limit(request: Request, state: StateDep) -> None:
    await _hit(state, f"auth:{_client(request)}", RateLimits.auth_per_window, RateLimits.window_s)


def parse_uuid_list(raw: str | None, field: str) -> tuple[uuid.UUID, ...]:
    if not raw:
        return ()
    try:
        return tuple(uuid.UUID(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError:
        raise APIError(422, "validation_error", f"{field} must be comma-separated UUIDs") from None
