from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import numpy as np
import pytest
from starlette.websockets import WebSocketDisconnect

from backend.api.routers.ws import AUDIO_TAG, IngestLimits
from backend.core.protocols import AudioSource
from tests.test_api.conftest import Harness, Script, write_video


def _upload(
    h: Harness, headers: dict[str, str], path: Path, name: str, ctype: str = "video/mp4"
) -> httpx.Response:
    with path.open("rb") as handle:
        response: httpx.Response = h.client.post(
            "/api/v1/uploads", headers=headers, files={"file": (name, handle, ctype)}
        )
        return response


def test_upload_probe_and_range_playback(make_harness: Callable[..., Harness], tmp_path: Path) -> None:
    h = make_harness()
    admin = h.register_admin()
    r = _upload(h, admin, write_video(tmp_path / "v.mp4", frames=20, fps=10), "lecture.mp4")
    assert r.status_code == 201
    body = r.json()
    assert (body["filename"], body["width"], body["height"], body["fps"]) == ("lecture.mp4", 64, 48, 10.0)
    assert body["duration_s"] == pytest.approx(2.0, abs=0.2)
    url = f"/api/v1/uploads/{body['upload_id']}/video"
    token = h.token(admin)

    full = h.client.get(f"{url}?token={token}")
    assert full.status_code == 200
    assert len(full.content) == body["size_bytes"]
    assert full.headers["accept-ranges"] == "bytes"
    part = h.client.get(url, headers=admin | {"Range": "bytes=10-19"})
    assert part.status_code == 206
    assert part.content == full.content[10:20]
    assert part.headers["content-range"] == f"bytes 10-19/{body['size_bytes']}"
    suffix = h.client.get(f"{url}?token={token}", headers={"Range": "bytes=-5"})
    assert suffix.content == full.content[-5:]
    open_end = h.client.get(f"{url}?token={token}", headers={"Range": f"bytes={body['size_bytes'] - 3}-"})
    assert open_end.content == full.content[-3:]
    bad = h.client.get(f"{url}?token={token}", headers={"Range": f"bytes={body['size_bytes'] + 5}-"})
    assert bad.status_code == 416
    assert h.client.get(f"{url}?token={token}", headers={"Range": "items=1-2"}).status_code == 416
    assert h.client.get(url).status_code == 401
    missing = h.client.get(f"/api/v1/uploads/00000000-0000-0000-0000-000000000000/video?token={token}")
    assert missing.status_code == 404


def test_upload_rejections(make_harness: Callable[..., Harness], tmp_path: Path) -> None:
    h = make_harness(max_upload_mb=1)
    admin = h.register_admin()
    viewer = h.add_user(admin, "vera", "viewer")
    video = write_video(tmp_path / "ok.mp4")
    assert _upload(h, viewer, video, "ok.mp4").status_code == 403
    text = tmp_path / "notes.txt"
    text.write_text("hello")
    r = _upload(h, admin, text, "notes.txt", "text/plain")
    assert r.status_code == 415
    fake = tmp_path / "fake.mp4"
    fake.write_bytes(b"\x00" * 2048)
    assert _upload(h, admin, fake, "fake.mp4").status_code == 415
    big = tmp_path / "big.mp4"
    big.write_bytes(b"\x00" * (3 * 1024 * 1024))
    r = _upload(h, admin, big, "big.mp4")
    assert r.status_code == 413
    assert list(h.settings.upload_dir.iterdir()) == []  # partial files cleaned up


def _create(h: Harness, headers: dict[str, str], source_type: str) -> str:
    r = h.client.post(
        "/api/v1/sessions", headers=headers, json={"source_type": source_type, "rules_profile": "exam_strict"}
    )
    assert r.status_code == 201, r.text
    return str(r.json()["id"])


def test_session_websocket_streams_events(make_harness: Callable[..., Harness]) -> None:
    # The scripted source runs far faster than real time and anomalies aren't cached for late
    # subscribers. A phone that stays in view fires once, so it comes and goes in 200-frame
    # cycles (40 s of frame time, longer than the event cooldown): every cycle fires a fresh
    # anomaly, however late the socket connects.
    phone = frozenset(i for i in range(10_000) if (i // 100) % 2 == 1)
    h = make_harness(Script(live_frames=10_000, phone_frames=phone))
    admin = h.register_admin()
    viewer = h.add_user(admin, "vera", "viewer")
    sid = _create(h, admin, "webcam")
    seen: set[str] = set()
    with h.client.websocket_connect(f"/ws/session/{sid}?token={h.token(viewer)}") as ws:
        ws.send_text(json.dumps({"type": "ping"}))
        for _ in range(400):
            message = json.loads(ws.receive_text())
            seen.add(message["type"])
            if message["type"] == "anomaly":
                assert message["level"] in ("low", "medium", "high")
                assert "snapshot_path" not in message
            if message["type"] == "overlay":
                assert message["session_id"] == sid
            if {"pong", "status", "activity", "overlay", "anomaly"} <= seen:
                break
    assert {"pong", "status", "activity", "overlay", "anomaly"} <= seen
    # reconnect: the cached status + activity arrive first
    with h.client.websocket_connect(f"/ws/session/{sid}?token={h.token(viewer)}") as ws:
        first = {json.loads(ws.receive_text())["type"], json.loads(ws.receive_text())["type"]}
        assert first == {"status", "activity"}
    h.client.patch(f"/api/v1/sessions/{sid}", headers=admin, json={"status": "completed"})


@pytest.mark.parametrize(
    ("path_suffix", "code"),
    [("?token=bad", 4401), ("", 4401)],
)
def test_session_websocket_rejects_bad_tokens(
    make_harness: Callable[..., Harness], path_suffix: str, code: int
) -> None:
    h = make_harness()
    h.register_admin()
    with (
        pytest.raises(WebSocketDisconnect) as info,
        h.client.websocket_connect(f"/ws/session/x{path_suffix}") as ws,
    ):
        ws.receive_text()
    assert info.value.code == code


def test_session_websocket_unknown_session(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    admin = h.register_admin()
    for sid in ("not-a-uuid", "00000000-0000-0000-0000-000000000000"):
        with (
            pytest.raises(WebSocketDisconnect) as info,
            h.client.websocket_connect(f"/ws/session/{sid}?token={h.token(admin)}") as ws,
        ):
            ws.receive_text()
        assert info.value.code == 4404


def test_browser_ingest_feeds_pipeline(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(target_fps=5)
    admin = h.register_admin()
    viewer = h.add_user(admin, "vera", "viewer")
    r = h.client.post(
        "/api/v1/sessions", headers=admin, json={"source_type": "browser", "rules_profile": "exam_strict"}
    )
    created = r.json()
    sid = created["id"]
    assert created["source_id"] == "browser"
    assert created["ingest_url"] == f"ws://testserver/ws/ingest/{sid}"

    with (
        pytest.raises(WebSocketDisconnect) as info,
        h.client.websocket_connect(f"/ws/ingest/{sid}?token={h.token(viewer)}") as ws,
    ):
        ws.receive_text()
    assert info.value.code == 4403

    with h.client.websocket_connect(f"/ws/ingest/{sid}?token={h.token(admin)}") as ws:
        ws.send_json({"type": "hello", "width": 64, "height": 36, "fps": 5})
        assert ws.receive_json() == {"type": "ack", "accepted": True, "audio": False}
        ws.send_text("ignored text frame")
        for _ in range(30):  # far above 5 fps * 1.5 within one second
            ws.send_bytes(b"\xff\xd8jpeg")
        assert ws.receive_json() == {"type": "throttle", "fps": 5.0}

    def processed() -> bool:
        runner = h.manager.get(sid) if h.manager is not None else None
        return runner is not None and runner.stats.frames >= 10

    h.wait_for(processed)
    done = h.client.patch(f"/api/v1/sessions/{sid}", headers=admin, json={"status": "completed"}).json()
    assert done["total_frames"] >= 10

    # ingest into a finished session is refused
    with (
        pytest.raises(WebSocketDisconnect) as info,
        h.client.websocket_connect(f"/ws/ingest/{sid}?token={h.token(admin)}") as ws,
    ):
        ws.receive_text()
    assert info.value.code == 4404


def test_browser_ingest_carries_microphone_audio(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(target_fps=5)
    admin = h.register_admin()
    created = h.client.post(
        "/api/v1/sessions",
        headers=admin,
        json={"source_type": "browser", "rules_profile": "exam_strict", "audio": True},
    ).json()
    sid = created["id"]
    assert created["audio"] is True
    pcm = (np.sin(np.arange(4000) / 10) * 8000).astype("<i2").tobytes()  # 0.25 s at 16 kHz
    with h.client.websocket_connect(f"/ws/ingest/{sid}?token={h.token(admin)}") as ws:
        ws.send_json({"type": "hello", "width": 64, "height": 36, "fps": 5, "audio_sample_rate": 16000})
        assert ws.receive_json() == {"type": "ack", "accepted": True, "audio": True}
        for _ in range(30):  # sound never counts against the frame rate
            ws.send_bytes(AUDIO_TAG + pcm)
        ws.send_bytes(AUDIO_TAG + b"\x00" * (IngestLimits.max_audio_bytes + 2))  # too big: dropped
        ws.send_bytes(AUDIO_TAG + pcm)

        runner = h.manager.get(sid) if h.manager is not None else None
        assert runner is not None
        source = runner.source
        assert isinstance(source, AudioSource)
        chunks: list[tuple[np.ndarray, float]] = []

        def arrived() -> bool:
            chunks.extend(source.audio_until(1e12))
            return len(chunks) >= 31

        h.wait_for(arrived)
    assert len(chunks) == 31  # the oversized chunk never arrived
    assert sum(len(samples) for samples, _ in chunks) == 31 * 4000
    np.testing.assert_allclose(chunks[0][0][:3], np.sin(np.arange(3) / 10) * 8000 / 32768, atol=1e-4)
    assert runner.stats.frames == 0
    h.client.patch(f"/api/v1/sessions/{sid}", headers=admin, json={"status": "completed"})


def test_ingest_requires_hello(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    admin = h.register_admin()
    sid = h.client.post(
        "/api/v1/sessions", headers=admin, json={"source_type": "browser", "rules_profile": "exam_strict"}
    ).json()["id"]
    with h.client.websocket_connect(f"/ws/ingest/{sid}?token={h.token(admin)}") as ws:
        ws.send_json({"type": "frame"})
        with pytest.raises(WebSocketDisconnect) as info:
            ws.receive_text()
    assert info.value.code == 4400
    h.client.patch(f"/api/v1/sessions/{sid}", headers=admin, json={"status": "completed"})


def test_preview_mjpeg_rules(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(Script(live_frames=10_000))
    admin = h.register_admin()
    browser = h.client.post(
        "/api/v1/sessions", headers=admin, json={"source_type": "browser", "rules_profile": "exam_strict"}
    ).json()["id"]
    token = h.token(admin)
    assert h.client.get(f"/api/v1/sessions/{browser}/preview.mjpg").status_code == 401
    assert (
        h.client.get(f"/api/v1/sessions/{browser}/preview.mjpg?token={token}").json()["code"] == "no_preview"
    )
    h.client.patch(f"/api/v1/sessions/{browser}", headers=admin, json={"status": "completed"})
    cam = h.client.post(
        "/api/v1/sessions", headers=admin, json={"source_type": "webcam", "rules_profile": "exam_strict"}
    ).json()["id"]
    h.client.patch(f"/api/v1/sessions/{cam}", headers=admin, json={"status": "completed"})
    assert h.client.get(f"/api/v1/sessions/{cam}/preview.mjpg?token={token}").json()["code"] == "not_running"
