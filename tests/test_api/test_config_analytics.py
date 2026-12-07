from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path

from tests.test_api.conftest import Harness, Script, write_video


def test_profiles_crud_reset_and_signals(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    admin = h.register_admin()
    viewer = h.add_user(admin, "vera", "viewer")
    names = {p["name"]: p for p in h.client.get("/api/v1/config/profiles", headers=viewer).json()}
    assert {"exam_strict", "workspace_balanced", "self_track"} <= set(names)
    assert all(p["is_builtin"] for p in names.values())

    rules = h.client.get("/api/v1/config/rules?profile=exam_strict", headers=viewer).json()
    original_count = len(rules["rules"])
    assert names["exam_strict"]["rule_count"] == original_count
    rules["rules"] = rules["rules"][:1]
    rules["thresholds"] = {"low": 0.2, "medium": 0.5, "high": 0.9}
    assert (
        h.client.put("/api/v1/config/rules?profile=exam_strict", headers=viewer, json=rules).status_code
        == 403
    )
    r = h.client.put("/api/v1/config/rules?profile=exam_strict", headers=admin, json=rules)
    assert r.status_code == 200
    assert len(h.client.get("/api/v1/config/rules?profile=exam_strict", headers=admin).json()["rules"]) == 1
    assert (
        h.client.put("/api/v1/config/rules?profile=self_track", headers=admin, json=rules).status_code == 422
    )
    bad = rules | {"thresholds": {"low": 0.9, "medium": 0.5, "high": 0.2}}
    assert (
        h.client.put("/api/v1/config/rules?profile=exam_strict", headers=admin, json=bad).status_code == 422
    )

    reset = h.client.post("/api/v1/config/profiles/exam_strict/reset", headers=admin).json()
    assert len(reset["rules"]) == original_count
    custom = rules | {"name": "night_shift", "description": "custom"}
    assert h.client.post("/api/v1/config/profiles", headers=admin, json=custom).status_code == 201
    assert h.client.post("/api/v1/config/profiles", headers=admin, json=custom).status_code == 409
    assert h.client.post("/api/v1/config/profiles/night_shift/reset", headers=admin).status_code == 409
    assert h.client.delete("/api/v1/config/profiles/exam_strict", headers=admin).status_code == 409
    assert h.client.delete("/api/v1/config/profiles/night_shift", headers=admin).status_code == 204
    assert h.client.get("/api/v1/config/rules?profile=night_shift", headers=admin).status_code == 404

    signals = h.client.get("/api/v1/config/signals", headers=viewer).json()
    types = {s["name"]: s["type"] for s in signals["signals"]}
    assert (types["phone_visible"], types["person_count"], types["posture"], types["head_yaw_deg"]) == (
        "bool",
        "number",
        "string",
        "number",
    )
    assert "focused_work" in signals["activity_labels"]


def test_retention_config_applies_to_new_sessions(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    admin = h.register_admin()
    current = h.client.get("/api/v1/config/retention", headers=admin).json()
    assert current == {
        "retention_days": h.settings.retention_days,
        "save_flagged_frames": h.settings.save_flagged_frames,
        "blur_faces": h.settings.blur_faces_in_snapshots,
        "last_purge_at": None,  # never purged yet
        "last_purged_sessions": None,
    }
    new = {"retention_days": 7, "save_flagged_frames": True, "blur_faces": False}
    assert h.client.put("/api/v1/config/retention", headers=admin, json=new).json() == new
    after = h.client.get("/api/v1/config/retention", headers=admin).json()
    assert {k: after[k] for k in new} == new
    assert h.manager is not None
    assert h.manager.settings.save_flagged_frames is True
    assert h.manager.settings.blur_faces_in_snapshots is False
    assert (
        h.client.put("/api/v1/config/retention", headers=admin, json=new | {"retention_days": 0}).status_code
        == 422
    )
    # persisted across restarts
    h.client.__exit__(None, None, None)
    h.client.__enter__()
    restarted = h.client.get("/api/v1/config/retention", headers=admin).json()
    assert {k: restarted[k] for k in new} == new


def _completed_session(h: Harness, headers: dict[str, str], upload_id: str, profile: str, name: str) -> str:
    sid = str(
        h.client.post(
            "/api/v1/sessions",
            headers=headers,
            json={
                "source_type": "file",
                "source_id": upload_id,
                "rules_profile": profile,
                "metadata": {"name": name},
            },
        ).json()["id"]
    )
    h.wait_for(
        lambda: h.client.get(f"/api/v1/sessions/{sid}", headers=headers).json()["status"] == "completed"
    )
    return sid


def test_analytics_endpoints(make_harness: Callable[..., Harness], tmp_path: Path) -> None:
    h = make_harness(Script(phone_frames=range(10, 40), file_frames=60))
    admin = h.register_admin()
    monitor = h.add_user(admin, "mona", "monitor")
    with write_video(tmp_path / "a.mp4").open("rb") as handle:
        upload_id = h.client.post(
            "/api/v1/uploads", headers=admin, files={"file": ("a.mp4", handle, "video/mp4")}
        ).json()["upload_id"]
    s1 = _completed_session(h, admin, upload_id, "exam_strict", "Admin run")
    s2 = _completed_session(h, monitor, upload_id, "workspace_balanced", "Mona run")

    summary = h.client.get("/api/v1/analytics/summary", headers=monitor).json()
    assert summary["sessions"] == 2
    assert summary["anomaly_count"] >= 1
    assert summary["most_common_activity"] is not None
    assert summary["avg_focus_score"] is not None
    only = h.client.get(f"/api/v1/analytics/summary?session_ids={s1}", headers=monitor).json()
    assert only["sessions"] == 1
    assert (
        h.client.get("/api/v1/analytics/summary?rules_profile=workspace_balanced", headers=monitor).json()[
            "sessions"
        ]
        == 1
    )
    assert h.client.get("/api/v1/analytics/summary?session_ids=nope", headers=monitor).status_code == 422

    breakdown = h.client.get("/api/v1/analytics/activity-breakdown", headers=monitor).json()
    assert abs(sum(breakdown["fractions"].values()) - 1) < 1e-3
    assert breakdown["seconds"]

    trend = h.client.get("/api/v1/analytics/anomaly-trend?granularity=hour", headers=monitor).json()[
        "buckets"
    ]
    assert sum(b["low"] + b["medium"] + b["high"] for b in trend) == summary["anomaly_count"]
    focus = h.client.get("/api/v1/analytics/focus-trend?granularity=week", headers=monitor).json()["points"]
    assert sum(p["sessions"] for p in focus) == 2
    cells = h.client.get("/api/v1/analytics/distraction-heatmap", headers=monitor).json()["cells"]
    assert all(0 <= c["weekday"] <= 6 and 0 <= c["hour"] <= 23 for c in cells)
    assert sum(c["count"] for c in cells) >= summary["anomaly_count"]

    by_session = h.client.get(f"/api/v1/analytics/compare?session_ids={s1},{s2}", headers=monitor).json()[
        "items"
    ]
    assert [i["name"] for i in by_session] == ["Admin run", "Mona run"]
    users = {u["username"]: u["id"] for u in h.client.get("/api/v1/users/directory", headers=monitor).json()}
    by_user = h.client.get(
        f"/api/v1/analytics/compare?user_ids={users['admin']},{users['mona']},{uuid.uuid4()}", headers=monitor
    ).json()["items"]
    assert [i["name"] for i in by_user] == ["admin", "mona"]
    assert all(i["total_duration_s"] > 0 for i in by_user)
    windowed = h.client.get(
        f"/api/v1/analytics/compare?user_ids={users['mona']}&from=2999-01-01T00:00:00Z", headers=monitor
    ).json()["items"]
    assert windowed[0]["total_duration_s"] == 0
    assert h.client.get("/api/v1/analytics/compare", headers=monitor).status_code == 422
    too_many = ",".join(str(uuid.uuid4()) for _ in range(21))
    assert (
        h.client.get(f"/api/v1/analytics/compare?session_ids={too_many}", headers=monitor).status_code == 422
    )
