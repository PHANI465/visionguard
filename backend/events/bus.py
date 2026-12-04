"""Async EventBus implementing the EventSink protocol.

Pipeline threads call ``emit`` (thread-safe, non-blocking). Events are queued on
the event loop and fanned out, in order, to the subscribers. Under backpressure
OverlayEvents are dropped first; activity/anomaly/status/session events are
never dropped (the queue may exceed its soft limit for them instead).
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import structlog

from backend.core.events import OverlayEvent, VGEvent

log = structlog.get_logger()

Subscriber = Callable[[VGEvent], Awaitable[None]]


@dataclass
class BusStats:
    emitted: int = 0
    delivered: int = 0
    dropped_overlays: int = 0
    subscriber_errors: int = 0


class EventBus:
    def __init__(self, max_depth: int = 1000) -> None:
        self.max_depth = max_depth
        self.stats = BusStats()
        self._queue: collections.deque[VGEvent] = collections.deque()
        self._subscribers: list[Subscriber] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wakeup: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None
        self._idle: asyncio.Event | None = None

    def subscribe(self, subscriber: Subscriber) -> None:
        self._subscribers.append(subscriber)

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._wakeup = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._task = asyncio.create_task(self._run(), name="event-bus")

    async def stop(self) -> None:
        """Deliver what is queued, then stop."""
        await self.drain()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def drain(self) -> None:
        """Wait until every queued event has been delivered."""
        if self._idle is not None:
            while self._queue or not self._idle.is_set():
                await self._idle.wait()
                await asyncio.sleep(0)

    # -- EventSink ---------------------------------------------------------------------------

    def emit(self, event: VGEvent) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            log.warning("event_bus_not_running", type=event.type)
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            self._enqueue(event)
        else:
            loop.call_soon_threadsafe(self._enqueue, event)

    async def publish(self, event: VGEvent) -> None:
        """Emit from async code on the bus loop."""
        self._enqueue(event)

    # -- internals ---------------------------------------------------------------------------

    def _enqueue(self, event: VGEvent) -> None:
        self.stats.emitted += 1
        if len(self._queue) >= self.max_depth:
            if isinstance(event, OverlayEvent):
                self.stats.dropped_overlays += 1
                return
            for i, queued in enumerate(self._queue):
                if isinstance(queued, OverlayEvent):
                    del self._queue[i]
                    self.stats.dropped_overlays += 1
                    break
        self._queue.append(event)
        if self._idle is not None:
            self._idle.clear()
        if self._wakeup is not None:
            self._wakeup.set()

    async def _run(self) -> None:
        assert self._wakeup is not None
        assert self._idle is not None
        while True:
            if not self._queue:
                self._idle.set()
                self._wakeup.clear()
                await self._wakeup.wait()
                continue
            event = self._queue.popleft()
            for subscriber in self._subscribers:
                try:
                    await subscriber(event)
                except Exception:
                    self.stats.subscriber_errors += 1
                    log.exception(
                        "event_subscriber_failed", type=event.type, session_id=str(event.session_id)
                    )
            self.stats.delivered += 1
