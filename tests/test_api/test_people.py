"""W3 contracts over HTTP: people/presence, phone episodes, Session.live, profile snapshot, preview fps."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import asyncpg

from backend.core.events import (
    PersonEvent,
    PersonEventKind,
    PhoneEpisodeEvent,
    SessionLifecycleEvent,
    VGEvent,
)
from backend.core.types import PhoneInteraction, PresenceState
from tests.test_api.conftest import PG_ADMIN_DSN, TEST_DB, Harness, Script

T0 = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)


def _at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def _iso(seconds: float) -> str:
    return _at(seconds).isoformat().replace("+00:00", "Z")


def _insert_active_session(h: Harness, headers: dict[str, str]) -> uuid.UUID:
    """A pre-W3-style row: no profile snapshot, no runner, fixed start time."""
    me = h.client.get("/api/v1/auth/me", headers=headers).json()
    sid = uuid.uuid4()

    async def insert() -> None:
        conn = await asyncpg.connect(PG_ADMIN_DSN.replace("/postgres", f"/{TEST_DB}"))
        await conn.execute(
            "INSERT INTO sessions (id, user_id, source_type, source_id, rules_profile, target_fps, status, "
            "total_frames, metadata, started_at) "
            "VALUES ($1, $2, 'webcam', '0', 'exam_strict', 5, 'active', 0, '{}', $3)",
            sid,
            uuid.UUID(me["id"]),
            T0,
        )
        await conn.close()

    asyncio.run(insert())
    return sid


def _emit(h: Harness, *events: VGEvent) -> None:
    app: Any = h.client.app
    for event in events:
        app.state.vg.bus.emit(event)


def _person(
    sid: uuid.UUID, pid: int, kind: PersonEventKind, state: PresenceState, t: float, **kw: Any
) -> PersonEvent:
    return PersonEvent(
        session_id=sid,
        timestamp=_at(t),
        person_id=pid,
        event=kind,
        state=state,
        frame_number=int(t * 5),
        **kw,
    )


def test_people_phone_episodes_and_summary(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    admin = h.register_admin()
    sid = _insert_active_session(h, admin)
    base = f"/api/v1/sessions/{sid}"

    empty = h.client.get(f"{base}/people", headers=admin).json()
    assert empty == {"session_id": str(sid), "people": [], "intervals": []}
    assert h.client.get(f"{base}/phone-episodes", headers=admin).json()["total"] == 0
    r = h.client.get(f"{base}/profile", headers=admin)
    assert (r.status_code, r.json()["code"]) == (404, "no_snapshot")

    present, away, absent = PresenceState.PRESENT, PresenceState.AWAY, PresenceState.ABSENT
    _emit(
        h,
        _person(sid, 1, "appeared", present, 0, seat=1, is_primary=True),
        _person(sid, 2, "appeared", present, 10, seat=2),
        _person(sid, 1, "state_changed", away, 20, seat=1, is_primary=True),
        _person(sid, 1, "state_changed", present, 30, seat=1, is_primary=True),
        _person(sid, 2, "left", absent, 40, seat=2),
        _person(sid, 1, "left", absent, 50, seat=1, is_primary=True),
        _person(sid, 1, "returned", present, 60, seat=1, is_primary=True, absent_s=10.0),
    )
    first = PhoneEpisodeEvent(
        session_id=sid,
        timestamp=_at(5),
        person_id=1,
        event="started",
        started_at=_at(5),
        interaction=PhoneInteraction.HOLDING,
        interaction_seconds={PhoneInteraction.HOLDING: 0.0},
        frame_number=25,
    )
    _emit(h, first)

    def episode_open() -> bool:
        items = h.client.get(f"{base}/phone-episodes", headers=admin).json()["items"]
        return len(items) == 1 and items[0]["ended_at"] is None

    h.wait_for(episode_open)  # flushed as an open row, so "ended" below exercises the upsert
    ended = first.model_copy(
        update={
            "timestamp": _at(15),
            "event": "ended",
            "ended_at": _at(15),
            "duration_s": 10.0,
            "interaction": PhoneInteraction.TEXTING,
            "interaction_seconds": {PhoneInteraction.TEXTING: 8.0, PhoneInteraction.HOLDING: 2.0},
            "frame_number": 75,
        }
    )
    still_open = PhoneEpisodeEvent(
        session_id=sid,
        timestamp=_at(70),
        person_id=1,
        event="started",
        started_at=_at(70),
        interaction=PhoneInteraction.CALLING,
        interaction_seconds={PhoneInteraction.CALLING: 0.0},
        frame_number=350,
    )
    _emit(
        h,
        ended,
        still_open,
        SessionLifecycleEvent(session_id=sid, timestamp=_at(100), event="ended", status="completed"),
    )
    h.wait_for(lambda: h.client.get(base, headers=admin).json()["status"] == "completed")

    report = h.client.get(f"{base}/people", headers=admin).json()
    p1, p2 = report["people"]
    assert p1 == {
        "person_id": 1,
        "label": "P1",
        "seat": 1,
        "is_primary": True,
        "first_seen": _iso(0),
        "last_seen": _iso(100),  # still visible at session end
        "present_s": 80.0,
        "away_s": 10.0,
        "absent_s": 10.0,
        "departures": 1,
        "phone_s": 40.0,  # 10 s ended + 30 s still open at the end
        "phone_episodes": 2,
    }
    assert (p2["seat"], p2["is_primary"], p2["last_seen"]) == (2, False, _iso(40))
    assert (p2["present_s"], p2["away_s"], p2["absent_s"], p2["departures"]) == (30.0, 0.0, 60.0, 1)
    assert (p2["phone_s"], p2["phone_episodes"]) == (0.0, 0)
    assert [(i["person_id"], i["state"], i["start"], i["end"]) for i in report["intervals"]] == [
        (1, "present", _iso(0), _iso(20)),
        (2, "present", _iso(10), _iso(40)),
        (1, "away", _iso(20), _iso(30)),
        (1, "present", _iso(30), _iso(50)),
        (2, "absent", _iso(40), _iso(100)),
        (1, "absent", _iso(50), _iso(60)),
        (1, "present", _iso(60), _iso(100)),
    ]

    episodes = h.client.get(f"{base}/phone-episodes?person_id=1", headers=admin).json()
    assert episodes["total"] == 2
    done, open_ = episodes["items"]
    assert done["id"] == str(first.episode_id)
    assert (done["ended_at"], done["duration_s"], done["interaction"]) == (_iso(15), 10.0, "texting")
    assert done["interaction_seconds"] == {"texting": 8.0, "holding": 2.0}
    assert (open_["started_at"], open_["ended_at"], open_["interaction"]) == (_iso(70), None, "calling")
    assert h.client.get(f"{base}/phone-episodes?person_id=2", headers=admin).json()["total"] == 0
    assert h.client.get(f"{base}/phone-episodes?page_size=1&page=2", headers=admin).json()["items"][0][
        "id"
    ] == str(still_open.episode_id)
    assert h.client.get(f"{base}/phone-episodes?person_id=0", headers=admin).status_code == 422

    summary = h.client.get(base, headers=admin).json()["summary"]
    assert (summary["people_count"], summary["phone_seconds"], summary["phone_episode_count"]) == (2, 40.0, 2)
    missing = f"/api/v1/sessions/{uuid.uuid4()}"
    for path in ("people", "phone-episodes", "profile"):
        assert h.client.get(f"{missing}/{path}", headers=admin).status_code == 404


def test_same_instant_state_changes_leave_no_zero_length_intervals(
    make_harness: Callable[..., Harness],
) -> None:
    """The tracker confirms a seated person as appeared(away) then present in one frame.

    That burst must read as one present interval, not a zero-length away row that a UI would
    list as a departure. A same-instant flip back to the prior state rejoins that interval.
    """
    h = make_harness()
    admin = h.register_admin()
    sid = _insert_active_session(h, admin)
    present, away, absent = PresenceState.PRESENT, PresenceState.AWAY, PresenceState.ABSENT
    _emit(
        h,
        _person(sid, 1, "appeared", away, 0),
        _person(sid, 1, "state_changed", present, 0, seat=1),
        _person(sid, 1, "seat_changed", present, 0, seat=1),
        _person(sid, 1, "state_changed", away, 5, seat=1),
        _person(sid, 1, "state_changed", present, 5, seat=1),
        _person(sid, 1, "left", absent, 15, seat=1),
        SessionLifecycleEvent(session_id=sid, timestamp=_at(40), event="ended", status="completed"),
    )
    base = f"/api/v1/sessions/{sid}"
    h.wait_for(lambda: h.client.get(base, headers=admin).json()["status"] == "completed")

    report = h.client.get(f"{base}/people", headers=admin).json()
    assert [(i["state"], i["start"], i["end"]) for i in report["intervals"]] == [
        ("present", _iso(0), _iso(15)),
        ("absent", _iso(15), _iso(40)),
    ]
    (person,) = report["people"]
    assert (person["present_s"], person["away_s"], person["absent_s"], person["departures"]) == (
        15.0,
        0.0,
        25.0,
        1,
    )


def test_live_state_profile_snapshot_and_preview_fps(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(Script(live_frames=10_000, second_person_frames=range(0, 10_000)))
    admin = h.register_admin()
    created = h.client.post(
        "/api/v1/sessions",
        headers=admin,
        json={"source_type": "webcam", "source_id": "0", "rules_profile": "exam_strict"},
    ).json()
    sid = created["id"]
    holder: dict[str, Any] = {}

    def live_ready() -> bool:
        holder["s"] = h.client.get(f"/api/v1/sessions/{sid}", headers=admin).json()
        live = holder["s"]["live"]
        return live is not None and live["state"] != "starting" and live["activity"] is not None

    h.wait_for(live_ready)
    live = holder["s"]["live"]
    assert live["people"] == 2  # no tracked people from the scripted perceptor -> person_count
    assert live["fps"] >= 0
    assert 0.0 <= live["severity"] <= 1.0
    assert live["level"] in ("none", "low", "medium", "high")
    listed = h.client.get("/api/v1/sessions?status=active", headers=admin).json()["items"]
    assert listed[0]["live"] is not None

    snapshot = h.client.get(f"/api/v1/sessions/{sid}/profile", headers=admin).json()
    assert snapshot["name"] == "exam_strict"
    assert snapshot["rules"]

    token = h.token(admin)
    for bad in ("0.1", "31", "abc"):
        r = h.client.get(f"/api/v1/sessions/{sid}/preview.mjpg?token={token}&fps={bad}")
        assert r.status_code == 422, bad

    done = h.client.patch(f"/api/v1/sessions/{sid}", headers=admin, json={"status": "completed"}).json()
    assert done["live"] is None
    assert done["summary"]["people_count"] == 0  # tracking produced no person events


def test_webhooks_accept_w3_event_types(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    admin = h.register_admin()
    url = "http://hooks.example.com/vg"
    ok = h.client.post(
        "/api/v1/webhooks", headers=admin, json={"url": url, "event_types": ["person", "phone_episode"]}
    )
    assert ok.status_code == 201, ok.text
    assert ok.json()["event_types"] == ["person", "phone_episode"]
    bad = h.client.post("/api/v1/webhooks", headers=admin, json={"url": url, "event_types": ["overlay"]})
    assert bad.status_code == 422
