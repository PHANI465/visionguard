from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import cast

import fakeredis
import pytest

from backend.api.deps import _hit
from backend.api.errors import APIError
from backend.api.state import AppState
from tests.test_api.conftest import PASSWORD, Harness


def test_first_user_becomes_admin_then_registration_closes(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    c = h.client
    assert c.get("/api/v1/auth/config").json() == {"allow_registration": True, "needs_admin": True}
    r = c.post(
        "/api/v1/auth/register", json={"username": "boss", "email": "Boss@Example.com", "password": PASSWORD}
    )
    assert r.status_code == 201
    assert r.json()["role"] == "admin"
    assert r.json()["email"] == "boss@example.com"
    assert c.get("/api/v1/auth/config").json() == {"allow_registration": False, "needs_admin": False}
    r = c.post(
        "/api/v1/auth/register", json={"username": "eve", "email": "eve@example.com", "password": PASSWORD}
    )
    assert r.status_code == 403
    assert r.json()["code"] == "forbidden"


def test_public_registration_gives_viewer_and_rejects_duplicates(
    make_harness: Callable[..., Harness],
) -> None:
    h = make_harness(allow_public_registration=True)
    h.register_admin()
    r = h.client.post(
        "/api/v1/auth/register", json={"username": "vic", "email": "vic@example.com", "password": PASSWORD}
    )
    assert r.status_code == 201, r.text
    assert r.json()["role"] == "viewer"
    dup = h.client.post(
        "/api/v1/auth/register", json={"username": "vic", "email": "x@example.com", "password": PASSWORD}
    )
    assert dup.status_code == 409
    assert dup.json()["code"] == "conflict"


def test_validation_errors_use_envelope(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    r = h.client.post("/api/v1/auth/register", json={"username": "a", "email": "nope", "password": "short"})
    assert r.status_code == 422
    body = r.json()
    assert body["code"] == "validation_error"
    assert {e["loc"][-1] for e in body["detail"]} == {"username", "email", "password"}


def test_login_by_username_or_email_and_me(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    headers = h.register_admin()
    assert h.client.get("/api/v1/auth/me", headers=headers).json()["username"] == "admin"
    by_email = h.client.post(
        "/api/v1/auth/login", json={"username": "ADMIN@example.com", "password": PASSWORD}
    )
    assert by_email.status_code == 200
    body = by_email.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == h.settings.access_token_expire_minutes * 60
    bad = h.client.post("/api/v1/auth/login", json={"username": "admin", "password": "wrong-password"})
    assert bad.status_code == 401
    assert bad.json()["code"] == "unauthorized"
    assert h.client.get("/api/v1/auth/me").status_code == 401
    assert h.client.get("/api/v1/auth/me", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_refresh_rotates_and_reuse_revokes_family(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    h.register_admin()
    first = h.client.post("/api/v1/auth/login", json={"username": "admin", "password": PASSWORD}).json()
    second = h.client.post("/api/v1/auth/refresh", json={"refresh_token": first["refresh_token"]})
    assert second.status_code == 200
    new = second.json()
    assert new["refresh_token"] != first["refresh_token"]
    # replaying the rotated token is treated as theft: it fails and the new token dies too
    assert (
        h.client.post("/api/v1/auth/refresh", json={"refresh_token": first["refresh_token"]}).status_code
        == 401
    )
    assert (
        h.client.post("/api/v1/auth/refresh", json={"refresh_token": new["refresh_token"]}).status_code == 401
    )
    # an access token is not a refresh token
    assert (
        h.client.post("/api/v1/auth/refresh", json={"refresh_token": new["access_token"]}).status_code == 401
    )


def test_logout_revokes_refresh_token(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    h.register_admin()
    tokens = h.client.post("/api/v1/auth/login", json={"username": "admin", "password": PASSWORD}).json()
    assert (
        h.client.post("/api/v1/auth/logout", json={"refresh_token": tokens["refresh_token"]}).status_code
        == 204
    )
    assert (
        h.client.post("/api/v1/auth/refresh", json={"refresh_token": tokens["refresh_token"]}).status_code
        == 401
    )
    assert h.client.post("/api/v1/auth/logout", json={"refresh_token": "junk"}).status_code == 204


def test_auth_rate_limit(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    h.register_admin()  # 1 register + 1 login
    codes = [
        h.client.post(
            "/api/v1/auth/login", json={"username": "admin", "password": "wrong-password"}
        ).status_code
        for _ in range(10)
    ]
    assert codes[-1] == 429
    assert codes.count(401) == 8
    r = h.client.post("/api/v1/auth/login", json={"username": "admin", "password": PASSWORD})
    assert r.status_code == 429
    assert r.json()["code"] == "rate_limited"
    assert int(r.headers["Retry-After"]) > 0


async def test_rate_limit_window_does_not_reset_at_minute_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """The burst straddles a wall-clock minute: the count must carry over (it used to reset)."""
    ticks = itertools.count()
    monkeypatch.setattr(time, "time", lambda: 119.5 + 0.1 * next(ticks))  # crosses t=120 s mid-burst
    state = cast(AppState, SimpleNamespace(redis=fakeredis.aioredis.FakeRedis()))
    for _ in range(3):
        await _hit(state, "auth:1.2.3.4", limit=3, window=60)
    with pytest.raises(APIError) as caught:
        await _hit(state, "auth:1.2.3.4", limit=3, window=60)
    assert caught.value.status_code == 429
    assert caught.value.headers is not None
    assert 0 < int(caught.value.headers["Retry-After"]) <= 60
    await _hit(state, "auth:5.6.7.8", limit=3, window=60)  # other clients have their own window


def test_user_admin_crud_and_roles(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    admin = h.register_admin()
    viewer = h.add_user(admin, "vera", "viewer")
    assert h.client.get("/api/v1/users", headers=viewer).status_code == 403
    page = h.client.get("/api/v1/users?page=1&page_size=1", headers=admin).json()
    assert page["total"] == 2
    assert len(page["items"]) == 1
    directory = h.client.get("/api/v1/users/directory", headers=viewer).json()
    assert [d["username"] for d in directory] == ["admin", "vera"]
    assert set(directory[0]) == {"id", "username"}

    vera_id = directory[1]["id"]
    r = h.client.patch(
        f"/api/v1/users/{vera_id}", headers=admin, json={"role": "monitor", "password": "new-password-123"}
    )
    assert r.json()["role"] == "monitor"
    h.login("vera", "new-password-123")
    h.client.patch(f"/api/v1/users/{vera_id}", headers=admin, json={"is_active": False})
    assert (
        h.client.post(
            "/api/v1/auth/login", json={"username": "vera", "password": "new-password-123"}
        ).status_code
        == 401
    )

    admin_id = directory[0]["id"]
    assert (
        h.client.patch(f"/api/v1/users/{admin_id}", headers=admin, json={"role": "viewer"}).status_code == 409
    )
    assert h.client.delete(f"/api/v1/users/{admin_id}", headers=admin).status_code == 409
    assert h.client.delete(f"/api/v1/users/{vera_id}", headers=admin).status_code == 204
    assert h.client.delete(f"/api/v1/users/{vera_id}", headers=admin).status_code == 404
    assert (
        h.client.patch(f"/api/v1/users/{vera_id}", headers=admin, json={"role": "admin"}).status_code == 404
    )
    dup = h.client.post(
        "/api/v1/users",
        headers=admin,
        json={"username": "admin", "email": "other@example.com", "password": PASSWORD, "role": "viewer"},
    )
    assert dup.status_code == 409


def test_internal_domain_emails_are_accepted(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    r = h.client.post(
        "/api/v1/auth/register",
        json={"username": "boss", "email": "Boss@Proctor.LOCAL", "password": PASSWORD},
    )
    assert r.status_code == 201, r.text
    assert r.json()["email"] == "boss@proctor.local"
    for bad in ("nope", "a@b", "a@-x.com", "@x.com"):
        r = h.client.post(
            "/api/v1/auth/register", json={"username": "eve", "email": bad, "password": PASSWORD}
        )
        assert r.status_code == 422, bad
