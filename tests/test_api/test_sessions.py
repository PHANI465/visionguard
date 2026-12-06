from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from pathlib import Path

import asyncpg

from tests.test_api.conftest import PG_ADMIN_DSN, TEST_DB, Harness, Script, write_video


def _upload(h: Harness, headers: dict[str, str], tmp_path: Path) -> str:
    video = write_video(tmp_path / "clip.mp4")
    with video.open("rb") as handle:
        r = h.client.post(
            "/api/v1/uploads", headers=headers, files={"file": ("clip.mp4", handle, "video/mp4")}
        )
    assert r.status_code == 201, r.text
    return str(r.json()["upload_id"])


def _wait_status(h: Harness, headers: dict[str, str], sid: str, status: str) -> dict[str, object]:
    holder: dict[str, dict[str, object]] = {}

    def done() -> bool:
        holder["s"] = h.client.get(f"/api/v1/sessions/{sid}", headers=headers).json()
        return holder["s"]["status"] == status

    h.wait_for(done)
    return holder["s"]


def test_file_session_runs_to_completion_with_report(
    make_harness: Callable[..., Harness], tmp_path: Path
) -> None:
    h = make_harness(Script(phone_frames=range(15, 35), file_frames=60), save_flagged_frames=True)
    admin = h.register_admin()
    upload_id = _upload(h, admin, tmp_path)
    r = h.client.post(
        "/api/v1/sessions",
        headers=admin,
        json={
            "source_type": "file",
            "source_id": upload_id,
            "rules_profile": "exam_strict",
            "target_fps": 5,
            "metadata": {"exam_name": "CS301 Midterm", "student_id": "stu_1"},
        },
    )
    assert r.status_code == 201, r.text
    created = r.json()
    sid = created["id"]
    assert created["websocket_url"] == f"ws://testserver/ws/session/{sid}"
    assert created["ingest_url"] is None
    assert created["status"] in ("active", "completed")

    session = _wait_status(h, admin, sid, "completed")
    assert session["total_frames"] == 60
    summary = session["summary"]
    assert isinstance(summary, dict)
    assert summary["anomaly_count"] >= 1
    assert summary["anomaly_count"] == session["anomaly_count"]
    assert abs(sum(summary["activity_breakdown"].values()) - 1.0) < 1e-3
    assert any(f["flag"].startswith("phone") for f in summary["top_flags"])
    assert session["focus_score"] == summary["focus_score"]

    timeline = h.client.get(f"/api/v1/sessions/{sid}/timeline", headers=admin).json()
    assert timeline["segments"]
    assert all(seg["start"] < seg["end"] for seg in timeline["segments"])
    frames = [seg["frame_number"] for seg in timeline["segments"]]
    assert all(isinstance(f, int) for f in frames)
    assert frames == sorted(frames)  # each segment is keyed by the frame it starts on
    assert all(isinstance(a["frame_number"], int) for a in timeline["anomalies"])
    assert len(timeline["anomalies"]) == summary["anomaly_count"]

    report = h.client.get(f"/api/v1/sessions/{sid}/report", headers=admin).json()
    assert report["session_id"] == sid
    assert report["anomaly_count_by_level"].keys() == {"low", "medium", "high"}

    events = h.client.get(f"/api/v1/sessions/{sid}/events?sort=-severity", headers=admin).json()
    assert events["total"] == summary["anomaly_count"]
    top = events["items"][0]
    assert top["severity"] == max(e["severity"] for e in events["items"])
    detail = h.client.get(f"/api/v1/events/{top['id']}", headers=admin).json()
    assert detail == top
    assert top["snapshot_url"] == f"/api/v1/events/{top['id']}/snapshot"
    snap = h.client.get(top["snapshot_url"], headers=admin)
    assert snap.status_code == 200
    assert snap.headers["content-type"] == "image/jpeg"
    assert snap.content[:2] == b"\xff\xd8"

    high = h.client.get(f"/api/v1/sessions/{sid}/events?level=high&level=medium", headers=admin).json()
    assert all(e["level"] in ("high", "medium") for e in high["items"])
    flagged = h.client.get(f"/api/v1/sessions/{sid}/events?flag=phone_detected", headers=admin).json()
    assert all("phone_detected" in e["flags"] for e in flagged["items"])


def test_live_session_stop_via_patch_and_live_report(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(Script(live_frames=10_000))
    admin = h.register_admin()
    monitor = h.add_user(admin, "mona", "monitor")
    r = h.client.post(
        "/api/v1/sessions",
        headers=monitor,
        json={"source_type": "webcam", "source_id": "0", "rules_profile": "exam_strict"},
    )
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    h.wait_for(
        lambda: (
            h.client.get(f"/api/v1/sessions/{sid}/report?live=true", headers=monitor).json()[
                "activity_seconds"
            ]
            != {}
        )
    )
    assert h.client.get(f"/api/v1/sessions/{sid}/report", headers=monitor).json()["code"] == "not_ready"
    live = h.client.get(f"/api/v1/sessions/{sid}", headers=monitor).json()
    assert live["status"] == "active"
    assert live["duration_s"] >= 0
    assert live["summary"] is None

    patched = h.client.patch(
        f"/api/v1/sessions/{sid}", headers=monitor, json={"status": "completed", "notes": "left early"}
    ).json()
    assert patched["status"] == "completed"
    assert patched["notes"] == "left early"
    assert patched["ended_at"] is not None
    assert patched["summary"] is not None
    assert h.client.get(f"/api/v1/sessions/{sid}/report", headers=monitor).status_code == 200


def test_create_session_errors(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(Script(live_frames=10_000), max_concurrent_sessions=1)
    admin = h.register_admin()
    viewer = h.add_user(admin, "vera", "viewer")
    body = {"source_type": "webcam", "source_id": "0", "rules_profile": "exam_strict"}
    assert h.client.post("/api/v1/sessions", headers=viewer, json=body).status_code == 403
    r = h.client.post("/api/v1/sessions", headers=admin, json=body | {"rules_profile": "nope"})
    assert (r.status_code, r.json()["code"]) == (422, "unknown_profile")
    r = h.client.post(
        "/api/v1/sessions", headers=admin, json={"source_type": "file", "source_id": "not-a-uuid"}
    )
    assert (r.status_code, r.json()["code"]) == (422, "unknown_upload")
    assert h.client.post("/api/v1/sessions", headers=admin, json=body | {"target_fps": 60}).status_code == 422

    first = h.client.post("/api/v1/sessions", headers=admin, json=body)
    assert first.status_code == 201
    r = h.client.post("/api/v1/sessions", headers=admin, json=body)
    assert (r.status_code, r.json()["code"]) == (409, "capacity")
    h.client.patch(f"/api/v1/sessions/{first.json()['id']}", headers=admin, json={"status": "completed"})

    h.script.fail_open = True
    r = h.client.post("/api/v1/sessions", headers=admin, json=body)
    assert (r.status_code, r.json()["code"]) == (422, "source_error")
    errored = h.client.get("/api/v1/sessions?status=error", headers=admin).json()
    assert errored["total"] == 1
    assert "camera 7 not found" in errored["items"][0]["error_message"]
    assert h.client.get(f"/api/v1/sessions/{uuid.uuid4()}", headers=admin).status_code == 404


def test_list_filters_sorting_and_pagination(make_harness: Callable[..., Harness], tmp_path: Path) -> None:
    h = make_harness(Script(phone_frames=range(5, 40), file_frames=50))
    admin = h.register_admin()
    upload_id = _upload(h, admin, tmp_path)
    ids = []
    for name, profile in (("Alpha exam", "exam_strict"), ("Beta exam", "self_track")):
        r = h.client.post(
            "/api/v1/sessions",
            headers=admin,
            json={
                "source_type": "file",
                "source_id": upload_id,
                "rules_profile": profile,
                "metadata": {"exam_name": name},
            },
        )
        ids.append(r.json()["id"])
        _wait_status(h, admin, r.json()["id"], "completed")
    page = h.client.get("/api/v1/sessions?page_size=1", headers=admin).json()
    assert (page["total"], len(page["items"]), page["items"][0]["id"]) == (2, 1, ids[1])
    oldest = h.client.get("/api/v1/sessions?sort=started_at", headers=admin).json()
    assert oldest["items"][0]["id"] == ids[0]
    found = h.client.get("/api/v1/sessions?q=alpha", headers=admin).json()
    assert [s["id"] for s in found["items"]] == [ids[0]]
    by_anomalies = h.client.get("/api/v1/sessions?sort=-anomaly_count", headers=admin).json()["items"]
    assert by_anomalies[0]["anomaly_count"] >= by_anomalies[1]["anomaly_count"]
    assert by_anomalies[0]["id"] == ids[0]  # self_track has alerts disabled
    many = h.client.get("/api/v1/sessions?min_anomalies=1", headers=admin).json()
    assert [s["id"] for s in many["items"]] == [ids[0]]
    by_focus = h.client.get("/api/v1/sessions?sort=-focus_score&status=completed", headers=admin).json()
    assert by_focus["total"] == 2
    me = h.client.get("/api/v1/auth/me", headers=admin).json()
    assert h.client.get(f"/api/v1/sessions?user_id={me['id']}", headers=admin).json()["total"] == 2
    assert h.client.get("/api/v1/sessions?from=2999-01-01T00:00:00Z", headers=admin).json()["total"] == 0
    assert h.client.get("/api/v1/sessions?to=2000-01-01T00:00:00Z", headers=admin).json()["total"] == 0


def test_delete_session_removes_rows_and_snapshots(
    make_harness: Callable[..., Harness], tmp_path: Path
) -> None:
    h = make_harness(Script(phone_frames=range(5, 40), file_frames=50), save_flagged_frames=True)
    admin = h.register_admin()
    monitor = h.add_user(admin, "mona", "monitor")
    upload_id = _upload(h, admin, tmp_path)
    sid = h.client.post(
        "/api/v1/sessions",
        headers=admin,
        json={"source_type": "file", "source_id": upload_id, "rules_profile": "exam_strict"},
    ).json()["id"]
    _wait_status(h, admin, sid, "completed")
    assert (h.settings.snapshot_dir / sid).is_dir()
    assert h.client.delete(f"/api/v1/sessions/{sid}", headers=monitor).status_code == 403
    assert h.client.delete(f"/api/v1/sessions/{sid}", headers=admin).status_code == 204
    assert h.client.get(f"/api/v1/sessions/{sid}", headers=admin).status_code == 404
    assert not (h.settings.snapshot_dir / sid).exists()


def test_delete_running_session_stops_pipeline(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(Script(live_frames=10_000))
    admin = h.register_admin()
    sid = h.client.post(
        "/api/v1/sessions",
        headers=admin,
        json={"source_type": "webcam", "source_id": "0", "rules_profile": "exam_strict"},
    ).json()["id"]
    assert h.manager is not None
    assert h.client.delete(f"/api/v1/sessions/{sid}", headers=admin).status_code == 204
    assert h.manager.active_ids() == []


def test_patch_metadata_and_stop_without_runner(make_harness: Callable[..., Harness]) -> None:
    """A session marked active whose pipeline is gone (e.g. crashed) can still be completed."""
    h = make_harness()
    admin = h.register_admin()
    me = h.client.get("/api/v1/auth/me", headers=admin).json()
    sid = str(uuid.uuid4())

    async def insert() -> None:
        conn = await asyncpg.connect(PG_ADMIN_DSN.replace("/postgres", f"/{TEST_DB}"))
        await conn.execute(
            "INSERT INTO sessions (id, user_id, source_type, source_id, rules_profile, target_fps, status, "
            "total_frames, metadata) VALUES ($1, $2, 'webcam', '0', 'exam_strict', 5, 'active', 0, '{}')",
            uuid.UUID(sid),
            uuid.UUID(me["id"]),
        )
        await conn.close()

    asyncio.run(insert())
    r = h.client.patch(f"/api/v1/sessions/{sid}", headers=admin, json={"metadata": {"room": "B12"}})
    assert r.json()["metadata"] == {"room": "B12"}
    assert r.json()["status"] == "active"
    done = h.client.patch(f"/api/v1/sessions/{sid}", headers=admin, json={"status": "completed"}).json()
    assert done["status"] == "completed"
    assert done["summary"]["focus_score"] is None
    assert done["summary"]["total_duration_s"] >= 0


def test_orphaned_active_sessions_are_closed_on_startup(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(Script(live_frames=10_000))
    admin = h.register_admin()
    sid = h.client.post(
        "/api/v1/sessions",
        headers=admin,
        json={"source_type": "webcam", "source_id": "0", "rules_profile": "exam_strict"},
    ).json()["id"]

    async def force_active() -> None:  # simulate a crash: the row stays active, no runner exists
        conn = await asyncpg.connect(PG_ADMIN_DSN.replace("/postgres", f"/{TEST_DB}"))
        await conn.execute("UPDATE sessions SET status='active', ended_at=NULL WHERE id=$1", uuid.UUID(sid))
        await conn.close()

    h.client.__exit__(None, None, None)
    asyncio.run(force_active())
    h.client.__enter__()
    after = h.client.get(f"/api/v1/sessions/{sid}", headers=admin).json()
    assert after["status"] == "error"
    assert "restarted" in after["error_message"]


def test_recorded_session_serves_its_video_and_delete_removes_it(
    make_harness: Callable[..., Harness], tmp_path: Path
) -> None:
    h = make_harness(Script(file_frames=30))
    admin = h.register_admin()
    upload_id = _upload(h, admin, tmp_path)
    body = {"source_type": "file", "source_id": upload_id, "rules_profile": "exam_strict"}
    plain = h.client.post("/api/v1/sessions", headers=admin, json=body).json()["id"]
    created = h.client.post("/api/v1/sessions", headers=admin, json={**body, "record": True}).json()
    sid = created["id"]
    assert created["record"] is True
    assert created["recording"] is None or created["status"] != "active"

    session = _wait_status(h, admin, sid, "completed")
    recording = session["recording"]
    assert isinstance(recording, dict)
    assert recording["url"] == f"/api/v1/sessions/{sid}/recording.mp4"
    assert recording["fps"] == 5
    assert (recording["width"], recording["height"]) == (64, 36)
    assert recording["duration_s"] > 0
    assert recording["gaps"] == []
    assert recording["codec"] in ("avc1", "mp4v")

    token = h.token(admin)
    assert h.client.get(recording["url"]).status_code == 401
    video = h.client.get(f"{recording['url']}?token={token}")
    assert video.status_code == 200
    assert video.headers["content-type"] == "video/mp4"
    assert video.content[4:8] == b"ftyp"
    part = h.client.get(f"{recording['url']}?token={token}", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206
    assert len(part.content) == 100

    other = _wait_status(h, admin, plain, "completed")
    assert other["record"] is False
    assert other["recording"] is None
    assert h.client.get(f"/api/v1/sessions/{plain}/recording.mp4?token={token}").json()["code"] == (
        "no_recording"
    )

    assert h.client.delete(f"/api/v1/sessions/{sid}", headers=admin).status_code == 204
    assert list(h.settings.recording_dir.iterdir()) == []
