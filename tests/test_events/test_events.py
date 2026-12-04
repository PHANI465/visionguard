from __future__ import annotations

import asyncio
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.core.events import (
    ActivityEvent,
    AnomalyEvent,
    OverlayEvent,
    PersonEvent,
    PhoneEpisodeEvent,
    SessionLifecycleEvent,
    StatusEvent,
    VGEvent,
)
from backend.core.types import ActivityLabel, BBox, PhoneInteraction, PresenceState, SeverityLevel
from backend.db.queries import focus_score, fractions
from backend.events.bus import EventBus
from backend.events.snapshots import FileSnapshotStore, blur_regions
from backend.events.webhooks import UnsafeTargetError, WebhookDispatcher, check_target, payload, sign

SID = uuid.uuid4()


def _overlay(seq: int) -> OverlayEvent:
    return OverlayEvent(session_id=SID, sequence=seq, width=10, height=10)


def _status() -> StatusEvent:
    return StatusEvent(session_id=SID, state="running")


async def test_bus_delivers_in_order_and_isolates_subscriber_errors() -> None:
    bus = EventBus(max_depth=100)
    got: list[VGEvent] = []

    async def good(event: VGEvent) -> None:
        got.append(event)

    async def bad(event: VGEvent) -> None:
        raise RuntimeError("boom")

    bus.subscribe(bad)
    bus.subscribe(good)
    await bus.start()
    events = [_overlay(i) for i in range(5)]
    for e in events:
        bus.emit(e)
    await bus.drain()
    assert got == events
    assert bus.stats.subscriber_errors == 5
    assert bus.stats.delivered == 5
    await bus.stop()


async def test_bus_emit_is_thread_safe() -> None:
    bus = EventBus(max_depth=10_000)
    got: list[VGEvent] = []

    async def sink(event: VGEvent) -> None:
        got.append(event)

    bus.subscribe(sink)
    await bus.start()

    def produce(offset: int) -> None:
        for i in range(200):
            bus.emit(_overlay(offset + i))

    threads = [threading.Thread(target=produce, args=(k * 1000,)) for k in range(4)]
    for t in threads:
        t.start()

    def join_all() -> None:
        for t in threads:
            t.join()

    await asyncio.to_thread(join_all)
    await asyncio.sleep(0.05)
    await bus.drain()
    assert len(got) == 800
    per_thread = [
        [e.sequence for e in got if isinstance(e, OverlayEvent) and e.sequence // 1000 == k] for k in range(4)
    ]
    assert all(seq == sorted(seq) for seq in per_thread)
    await bus.stop()


async def test_bus_drops_overlays_first_never_critical_events() -> None:
    bus = EventBus(max_depth=3)
    got: list[VGEvent] = []

    async def sink(event: VGEvent) -> None:
        got.append(event)

    bus.subscribe(sink)
    await bus.start()
    bus._enqueue(_overlay(1))  # fill without yielding to the loop
    bus._enqueue(_overlay(2))
    bus._enqueue(_status())
    bus._enqueue(_overlay(3))  # full + overlay -> dropped
    bus._enqueue(_status())  # full + critical -> evicts the oldest overlay
    bus._enqueue(_status())  # evicts the other overlay
    bus._enqueue(_status())  # no overlay left: exceeds the soft limit instead of dropping
    await bus.drain()
    assert [e.type for e in got] == ["status"] * 4
    assert bus.stats.dropped_overlays == 3
    await bus.stop()


def test_emit_before_start_is_ignored() -> None:
    bus = EventBus()
    bus.emit(_status())
    assert bus.stats.emitted == 0


async def test_publish_from_loop() -> None:
    bus = EventBus()
    got: list[VGEvent] = []

    async def sink(event: VGEvent) -> None:
        got.append(event)

    bus.subscribe(sink)
    await bus.start()
    bus.emit(_status())  # same-loop emit path
    await bus.publish(SessionLifecycleEvent(session_id=SID, event="started", status="active"))
    await bus.drain()
    assert [e.type for e in got] == ["status", "session"]
    await bus.stop()


def test_snapshot_store_blurs_faces_and_writes_jpeg(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (100, 200, 3), dtype=np.uint8)
    face = BBox(0.25, 0.2, 0.5, 0.8)
    blurred = FileSnapshotStore(tmp_path, lambda: True)
    path = Path(blurred.save("s1", "e1", image, [face]))
    assert path == tmp_path / "s1" / "e1.jpg"
    decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (100, 200, 3)
    raw = Path(FileSnapshotStore(tmp_path, lambda: False).save("s1", "e2", image, [face]))
    plain = cv2.imdecode(np.frombuffer(raw.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    face_region = (slice(30, 70), slice(60, 90))
    assert decoded[face_region].std() < plain[face_region].std() / 2  # face detail removed
    outside = (slice(0, 10), slice(150, 200))
    assert abs(float(decoded[outside].std()) - float(plain[outside].std())) < 15  # background kept


def test_blur_regions_skips_degenerate_boxes() -> None:
    image = np.full((10, 10, 3), 7, dtype=np.uint8)
    out = blur_regions(image, [BBox(0.5, 0.5, 0.5, 0.5)])
    assert np.array_equal(out, image)
    assert out is not image


def test_sign_and_payload() -> None:
    event = AnomalyEvent(
        session_id=SID,
        severity=0.9,
        level=SeverityLevel.HIGH,
        flags=["phone_detected"],
        rule_score=0.9,
        deviation_score=0.1,
        frame_number=3,
        snapshot_path="/secret/path.jpg",
    )
    delivery = uuid.uuid4()
    body = payload(event, delivery)
    assert b"snapshot_path" not in body
    assert f'"delivery_id":"{delivery}"'.encode() in body
    assert sign("k", body).startswith("sha256=")
    assert sign("k", body) != sign("other", body)


async def test_check_target_rules() -> None:
    for url in (
        "ftp://example.com",
        "http://",
        "http://127.0.0.1/",
        "http://169.254.169.254/latest",
        "http://[::ffff:10.0.0.1]/",
    ):
        with pytest.raises(UnsafeTargetError):
            await check_target(url, allow_private=False)
    with pytest.raises(UnsafeTargetError):
        await check_target("http://no-such-host.invalid/", allow_private=False)
    await check_target("http://127.0.0.1/", allow_private=True)
    await check_target("http://8.8.8.8/hook", allow_private=False)


def test_webhook_matching() -> None:
    from backend.db.models import Webhook

    hook = Webhook(event_types=["anomaly", "activity"], min_level="medium")
    anomaly = AnomalyEvent(
        session_id=SID,
        severity=0.4,
        level=SeverityLevel.LOW,
        flags=[],
        rule_score=0.4,
        deviation_score=0,
        frame_number=1,
    )
    assert not WebhookDispatcher.matches(hook, anomaly)
    assert WebhookDispatcher.matches(hook, anomaly.model_copy(update={"level": SeverityLevel.HIGH}))
    activity = ActivityEvent(
        session_id=SID, label=ActivityLabel.IDLE, confidence=0.9, changed=False, model="h", frame_number=1
    )
    assert not WebhookDispatcher.matches(hook, activity)
    assert WebhookDispatcher.matches(hook, activity.model_copy(update={"changed": True}))
    assert not WebhookDispatcher.matches(
        hook, SessionLifecycleEvent(session_id=SID, event="ended", status="completed")
    )
    people = Webhook(event_types=["person", "phone_episode"], min_level="high")
    left = PersonEvent(session_id=SID, person_id=1, event="left", state=PresenceState.ABSENT, frame_number=9)
    episode = PhoneEpisodeEvent(
        session_id=SID,
        person_id=1,
        event="started",
        started_at=left.timestamp,
        interaction=PhoneInteraction.HOLDING,
        frame_number=9,
    )
    assert WebhookDispatcher.matches(people, left)  # min_level only applies to anomalies
    assert WebhookDispatcher.matches(people, episode)
    assert not WebhookDispatcher.matches(people, anomaly.model_copy(update={"level": SeverityLevel.HIGH}))
    assert not WebhookDispatcher.matches(hook, left)


def test_focus_score_and_fractions() -> None:
    assert focus_score({}) is None
    assert focus_score({"absent": 30.0}) == 0.0
    assert focus_score({"focused_work": 30, "reading": 10, "phone_use": 40, "absent": 100}) == 50.0
    assert fractions({}) == {}
    assert fractions({"a": 1, "b": 3}) == {"a": 0.25, "b": 0.75}
