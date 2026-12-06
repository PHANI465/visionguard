"""Live label feedback: upsert, undo, validation, roles, summary and cascade delete."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

from tests.test_api.conftest import Harness
from tests.test_api.test_people import _insert_active_session, _iso


def _activity(
    key: str, predicted: str, verdict: str, start: float, end: float | None, **kw: Any
) -> dict[str, Any]:
    return {
        "item_key": key,
        "kind": "activity",
        "predicted": predicted,
        "verdict": verdict,
        "start_at": _iso(start),
        "end_at": _iso(end) if end is not None else None,
        "frame_number": int(start * 5),
        **kw,
    }


def test_feedback_upsert_summary_and_undo(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    admin = h.register_admin()
    sid = _insert_active_session(h, admin)
    url = f"/api/v1/sessions/{sid}/feedback"

    empty = h.client.get(url, headers=admin).json()
    assert (empty["total"], empty["accuracy"], empty["items"]) == (0, None, [])

    r = h.client.put(url, headers=admin, json=_activity("activity:0", "focused_work", "correct", 0, 10))
    assert r.status_code == 200, r.text
    first = r.json()
    assert (first["verdict"], first["corrected_label"], first["end_at"]) == ("correct", None, _iso(10))

    # Re-marking the same item updates it in place (same id), e.g. after the segment closed.
    r = h.client.put(
        url,
        headers=admin,
        json=_activity("activity:0", "focused_work", "wrong", 0, 12, corrected_label="reading"),
    )
    assert r.status_code == 200, r.text
    assert r.json()["id"] == first["id"]
    assert (r.json()["corrected_label"], r.json()["end_at"]) == ("reading", _iso(12))

    puts = [
        _activity("activity:60", "phone_use", "correct", 12, 20),
        _activity("activity:100", "focused_work", "wrong", 20, None, corrected_label="reading"),
        _activity("activity:150", "idle", "wrong", 30, None),  # wrong, label unknown
        {
            "item_key": f"anomaly:{uuid.uuid4()}",
            "kind": "anomaly",
            "predicted": "phone_visible",
            "verdict": "correct",
            "start_at": _iso(14),
        },
    ]
    for body in puts:
        assert h.client.put(url, headers=admin, json=body).status_code == 200

    s = h.client.get(url, headers=admin).json()
    assert (s["total"], s["correct"], s["wrong"], s["accuracy"]) == (5, 2, 3, 0.4)
    assert [i["item_key"] for i in s["items"]][:2] == ["activity:0", "activity:60"]  # ordered by start
    stats = {
        (b["kind"], b["predicted"]): (b["correct"], b["wrong"], b["accuracy"]) for b in s["by_prediction"]
    }
    assert stats == {
        ("activity", "focused_work"): (0, 2, 0.0),
        ("activity", "idle"): (0, 1, 0.0),
        ("activity", "phone_use"): (1, 0, 1.0),
        ("anomaly", "phone_visible"): (1, 0, 1.0),
    }
    assert s["confusion"] == [{"predicted": "focused_work", "actual": "reading", "count": 2}]

    assert h.client.delete(f"{url}/activity:150", headers=admin).status_code == 204
    assert h.client.delete(f"{url}/activity:150", headers=admin).status_code == 404
    assert h.client.get(url, headers=admin).json()["total"] == 4

    # Feedback is session data: deleting the session removes it (FK cascade).
    assert h.client.delete(f"/api/v1/sessions/{sid}", headers=admin).status_code == 204
    assert h.client.get(url, headers=admin).status_code == 404


def test_feedback_validation_and_roles(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    admin = h.register_admin()
    viewer = h.add_user(admin, "vic", "viewer")
    monitor = h.add_user(admin, "mona", "monitor")
    sid = _insert_active_session(h, admin)
    url = f"/api/v1/sessions/{sid}/feedback"
    ok = _activity("activity:0", "idle", "correct", 0, 5)

    bad_bodies = [
        _activity(
            "activity:0", "idle", "correct", 0, 5, corrected_label="reading"
        ),  # correction on "correct"
        _activity("activity:0", "idle", "wrong", 0, 5, corrected_label="idle"),  # same as predicted
        _activity("activity:0", "idle", "wrong", 0, 5, corrected_label="dancing"),  # unknown label
        _activity("activity:0", "idle", "wrong", 5, 1),  # ends before it starts
        _activity("activity 0", "idle", "correct", 0, 5),  # key charset
        {**ok, "kind": "anomaly", "verdict": "wrong", "corrected_label": "reading"},  # correction on anomaly
        {**ok, "verdict": "maybe"},
    ]
    for body in bad_bodies:
        assert h.client.put(url, headers=monitor, json=body).status_code == 422, body

    assert h.client.put(url, headers=viewer, json=ok).status_code == 403
    assert h.client.put(url, headers=monitor, json=ok).status_code == 200
    assert h.client.get(url, headers=viewer).json()["total"] == 1  # viewers can read the grade
    assert h.client.delete(f"{url}/activity:0", headers=viewer).status_code == 403
    assert h.client.put(url, json=ok).status_code == 401

    missing = f"/api/v1/sessions/{uuid.uuid4()}/feedback"
    assert h.client.put(missing, headers=monitor, json=ok).status_code == 404
    assert h.client.get(missing, headers=monitor).status_code == 404
    assert h.client.delete(f"{missing}/activity:0", headers=monitor).status_code == 404
