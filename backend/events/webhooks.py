"""Webhook delivery: HMAC-SHA256 signing, SSRF guard, retries with backoff, min_level filter."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import socket
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx
import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.config import Settings
from backend.core.events import (
    WEBHOOK_EVENT_TYPES,
    ActivityEvent,
    AnomalyEvent,
    PersonEvent,
    PhoneEpisodeEvent,
    SessionLifecycleEvent,
    VGEvent,
)
from backend.db.models import Webhook

log = structlog.get_logger()
LEVEL_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}


@dataclass(frozen=True)
class WebhookLimits:
    backoff_base_s: float = 0.5
    cache_ttl_s: float = 5.0
    max_in_flight: int = 16


class UnsafeTargetError(ValueError):
    """The URL resolves to a private, loopback, link-local or otherwise non-public address."""


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


async def check_target(url: str, allow_private: bool) -> None:
    """Reject non-http(s) URLs and hosts resolving to non-public IPs (checked at every delivery)."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise UnsafeTargetError("URL must be http(s) with a host")
    if allow_private:
        return
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(
            parts.hostname, parts.port or 443, type=socket.SOCK_STREAM
        )
    except socket.gaierror as exc:
        raise UnsafeTargetError(f"Cannot resolve {parts.hostname}") from exc
    addresses = {info[4][0] for info in infos}
    if not addresses or not all(_is_public(str(a)) for a in addresses):
        raise UnsafeTargetError("Webhook targets must resolve to public addresses")


def payload(event: VGEvent, delivery_id: uuid.UUID) -> bytes:
    body: dict[str, Any] = event.model_dump(mode="json")
    body["delivery_id"] = str(delivery_id)
    return json.dumps(body, separators=(",", ":")).encode()


@dataclass(frozen=True)
class DeliveryResult:
    delivered: bool
    status_code: int | None
    latency_ms: float
    error: str | None


class WebhookDispatcher:
    """EventBus subscriber. Deliveries run as background tasks so the bus never waits on HTTP."""

    def __init__(
        self,
        settings: Settings,
        sessionmaker: async_sessionmaker[AsyncSession],
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.sessionmaker = sessionmaker
        self.client = client or httpx.AsyncClient(
            timeout=settings.webhook_timeout_seconds, follow_redirects=False
        )
        self._cache: tuple[float, list[Webhook]] = (0.0, [])
        self._tasks: set[asyncio.Task[None]] = set()
        self._slots = asyncio.Semaphore(WebhookLimits.max_in_flight)

    def invalidate(self) -> None:
        self._cache = (0.0, [])

    async def _hooks(self) -> list[Webhook]:
        loaded_at, hooks = self._cache
        if time.monotonic() - loaded_at < WebhookLimits.cache_ttl_s:
            return hooks
        async with self.sessionmaker() as db:
            hooks = list((await db.execute(select(Webhook).where(Webhook.is_active.is_(True)))).scalars())
        self._cache = (time.monotonic(), hooks)
        return hooks

    @staticmethod
    def matches(hook: Webhook, event: VGEvent) -> bool:
        if event.type not in hook.event_types:
            return False
        if isinstance(event, AnomalyEvent):
            return LEVEL_RANK[event.level.value] >= LEVEL_RANK.get(hook.min_level, 1)
        if isinstance(event, ActivityEvent):
            return event.changed  # only label changes, not every 1 Hz classification
        # person / phone_episode events are already change-only; session = lifecycle
        return isinstance(event, SessionLifecycleEvent | PersonEvent | PhoneEpisodeEvent)

    async def __call__(self, event: VGEvent) -> None:
        if event.type not in WEBHOOK_EVENT_TYPES:
            return
        for hook in await self._hooks():
            if self.matches(hook, event):
                task = asyncio.create_task(self._deliver_and_record(hook.id, hook.url, hook.secret, event))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    async def wait_idle(self) -> None:
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def close(self) -> None:
        await self.wait_idle()
        await self.client.aclose()

    async def deliver(
        self, url: str, secret: str, event: VGEvent, retries: int | None = None
    ) -> DeliveryResult:
        delivery_id = uuid.uuid4()
        body = payload(event, delivery_id)
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "VisionGuard-Webhook/1",
            "X-VisionGuard-Event": event.type,
            "X-VisionGuard-Delivery": str(delivery_id),
            "X-VisionGuard-Timestamp": datetime.now(UTC).isoformat(),
            "X-VisionGuard-Signature": sign(secret, body),
        }
        attempts = 1 + (self.settings.webhook_max_retries if retries is None else retries)
        started = time.perf_counter()
        status: int | None = None
        error: str | None = None
        for attempt in range(attempts):
            try:
                await check_target(url, self.settings.webhook_allow_private_targets)
                async with self._slots:
                    response = await self.client.post(url, content=body, headers=headers)
                status, error = response.status_code, None
                if response.status_code < 500:
                    break
                error = f"HTTP {response.status_code}"
            except UnsafeTargetError as exc:
                error = str(exc)
                break  # not retryable
            except httpx.HTTPError as exc:
                error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            if attempt + 1 < attempts:
                await asyncio.sleep(WebhookLimits.backoff_base_s * 2**attempt)
        delivered = status is not None and 200 <= status < 300
        return DeliveryResult(delivered, status, round((time.perf_counter() - started) * 1000, 1), error)

    async def _deliver_and_record(self, hook_id: uuid.UUID, url: str, secret: str, event: VGEvent) -> None:
        result = await self.deliver(url, secret, event)
        async with self.sessionmaker() as db:
            hook = await db.get(Webhook, hook_id)
            if hook is None:
                return
            hook.last_status = result.status_code
            hook.last_delivery_at = datetime.now(UTC)
            hook.failure_count = 0 if result.delivered else hook.failure_count + 1
            await db.commit()
        if not result.delivered:
            log.warning(
                "webhook_failed", webhook_id=str(hook_id), status=result.status_code, error=result.error
            )
