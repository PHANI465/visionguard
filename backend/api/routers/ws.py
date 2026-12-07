"""WebSockets: live session events (Redis fan-out) and browser-camera JPEG ingest."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import json
import time
import uuid
from dataclasses import dataclass

import anyio
import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from redis.asyncio.client import PubSub
from redis.exceptions import RedisError

from backend.api.deps import has_role, user_from_token
from backend.api.state import AppState
from backend.core.types import SourceType
from backend.db.models import Session, User
from backend.events.subscribers import channel, last_key

router = APIRouter(tags=["websocket"])
log = structlog.get_logger()


@dataclass(frozen=True)
class WsCodes:
    bad_token: int = 4401
    forbidden: int = 4403
    no_session: int = 4404
    bad_message: int = 4400


@dataclass(frozen=True)
class IngestLimits:
    max_frame_bytes: int = 2 * 1024 * 1024
    throttle_tolerance: float = 1.5  # allowed burst over target_fps before asking the client to slow down
    throttle_notice_s: float = 5.0
    hello_timeout_s: float = 10.0
    # Microphone chunks (W4 P4): binary messages starting with AUDIO_TAG, then little-endian
    # int16 mono PCM at the hello's ``audio_sample_rate``. Anything else binary is a JPEG frame.
    max_audio_bytes: int = 256 * 1024


AUDIO_TAG = b"VGA1"


async def _authorize(ws: WebSocket, session_id: str, minimum: str) -> tuple[AppState, User, Session] | None:
    """Accept, then validate token/session; on failure close with the contract code and return None."""
    state: AppState = ws.app.state.vg
    await ws.accept()
    async with state.sessionmaker() as db:
        user = await user_from_token(state, db, ws.query_params.get("token"))
        if user is None:
            await ws.close(code=WsCodes.bad_token, reason="invalid token")
            return None
        if not has_role(user, minimum):
            await ws.close(code=WsCodes.forbidden, reason="forbidden")
            return None
        try:
            session = await db.get(Session, uuid.UUID(session_id))
        except ValueError:
            session = None
        if session is None:
            await ws.close(code=WsCodes.no_session, reason="no such session")
            return None
    return state, user, session


@router.websocket("/ws/session/{session_id}")
async def session_events(ws: WebSocket, session_id: str) -> None:
    auth = await _authorize(ws, session_id, "viewer")
    if auth is None:
        return
    state, _, session = auth
    pubsub = state.redis.pubsub()
    try:
        await pubsub.subscribe(channel(session.id))
        for kind in ("status", "activity"):
            cached = await state.redis.get(last_key(session.id, kind))
            if cached:
                await ws.send_text(cached.decode() if isinstance(cached, bytes) else str(cached))
        async with anyio.create_task_group() as tg:
            tg.start_soon(_forward, ws, pubsub, tg.cancel_scope)
            await _client_loop(ws)
            tg.cancel_scope.cancel()
    except (WebSocketDisconnect, RedisError):
        pass
    finally:
        with contextlib.suppress(Exception):
            await pubsub.unsubscribe()
            await pubsub.aclose()


async def _forward(ws: WebSocket, pubsub: PubSub, scope: anyio.CancelScope) -> None:
    try:
        while True:
            message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if message is not None and message.get("type") == "message":
                data = message["data"]
                await ws.send_text(data.decode() if isinstance(data, bytes) else str(data))
    except (WebSocketDisconnect, RuntimeError, RedisError):
        scope.cancel()


async def _client_loop(ws: WebSocket) -> None:
    while True:
        try:
            text = await ws.receive_text()
        except (WebSocketDisconnect, RuntimeError):
            return
        try:
            message = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(message, dict) and message.get("type") == "ping":
            await ws.send_text('{"type":"pong"}')


@router.websocket("/ws/ingest/{session_id}")
async def browser_ingest(ws: WebSocket, session_id: str) -> None:
    auth = await _authorize(ws, session_id, "monitor")
    if auth is None:
        return
    state, user, session = auth
    source = state.browser_ingest(session.id)
    if session.source_type != SourceType.BROWSER.value or session.status != "active" or source is None:
        await ws.close(code=WsCodes.no_session, reason="session is not an active browser session")
        return
    try:
        with anyio.fail_after(IngestLimits.hello_timeout_s):
            hello = await ws.receive_json()
        if not isinstance(hello, dict) or hello.get("type") != "hello":
            await ws.close(code=WsCodes.bad_message, reason="expected hello")
            return
        rate = hello.get("audio_sample_rate")
        audio_rate = int(rate) if session.audio and isinstance(rate, int | float) and rate > 0 else None
        await ws.send_json({"type": "ack", "accepted": True, "audio": audio_rate is not None})
        arrivals: collections.deque[float] = collections.deque()
        last_notice = 0.0
        max_rate = session.target_fps * IngestLimits.throttle_tolerance
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            data = message.get("bytes")
            if data is None:
                continue  # ignore stray text frames
            if data[:4] == AUDIO_TAG:
                if audio_rate is not None and len(data) <= IngestLimits.max_audio_bytes:
                    await anyio.to_thread.run_sync(source.push_audio, data[4:], audio_rate, time.time())
                continue
            if len(data) > IngestLimits.max_frame_bytes:
                continue
            now = time.monotonic()
            arrivals.append(now)
            while arrivals and now - arrivals[0] > 1.0:
                arrivals.popleft()
            if len(arrivals) > max_rate and now - last_notice > IngestLimits.throttle_notice_s:
                last_notice = now
                await ws.send_json({"type": "throttle", "fps": session.target_fps})
            await anyio.to_thread.run_sync(source.push_jpeg, data, time.time())
    except (WebSocketDisconnect, TimeoutError, asyncio.CancelledError, RuntimeError):
        pass
    log.info("ingest_closed", session_id=str(session.id), user=user.username)
