"""Password hashing (bcrypt) and JWT access/refresh tokens."""

from __future__ import annotations

import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

import bcrypt
import jwt

from backend.config import Settings

TokenKind = Literal["access", "refresh"]
_BCRYPT_MAX = 72  # bcrypt ignores bytes past 72; reject instead of silently truncating


def hash_password(password: str) -> str:
    raw = password.encode()
    if len(raw) > _BCRYPT_MAX:
        raise ValueError("password longer than 72 bytes")
    return bcrypt.hashpw(raw, bcrypt.gensalt()).decode()


def verify_password(password: str, password_hash: str) -> bool:
    raw = password.encode()
    if len(raw) > _BCRYPT_MAX:
        return False
    try:
        return bcrypt.checkpw(raw, password_hash.encode())
    except ValueError:
        return False


@dataclass(frozen=True)
class TokenClaims:
    user_id: uuid.UUID
    kind: TokenKind
    jti: str
    expires_at: datetime


def create_token(settings: Settings, user_id: uuid.UUID, kind: TokenKind) -> TokenClaims:
    now = datetime.now(UTC)
    ttl = (
        timedelta(minutes=settings.access_token_expire_minutes)
        if kind == "access"
        else timedelta(days=settings.refresh_token_expire_days)
    )
    return TokenClaims(user_id, kind, secrets.token_hex(16), now + ttl)


def encode_token(settings: Settings, claims: TokenClaims) -> str:
    payload = {
        "sub": str(claims.user_id),
        "typ": claims.kind,
        "jti": claims.jti,
        "exp": claims.expires_at,
        "iat": datetime.now(UTC),
    }
    return jwt.encode(payload, settings.jwt_secret.get_secret_value(), algorithm=settings.jwt_algorithm)


def decode_token(settings: Settings, token: str, kind: TokenKind) -> TokenClaims | None:
    """Return the claims, or None if the token is invalid, expired or of the wrong kind."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "typ", "jti", "exp"]},
        )
        if payload["typ"] != kind:
            return None
        return TokenClaims(
            uuid.UUID(payload["sub"]), kind, str(payload["jti"]), datetime.fromtimestamp(payload["exp"], UTC)
        )
    except (jwt.PyJWTError, ValueError, KeyError):
        return None
