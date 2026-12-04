from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Callable

import httpx

from tests.test_api.conftest import Harness, Script


def _verify(request: httpx.Request, secret: str) -> bool:
    expected = "sha256=" + hmac.new(secret.encode(), request.content, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, request.headers["X-VisionGuard-Signature"])


def test_webhook_crud_secret_once_and_test_delivery(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    admin = h.register_admin()
    monitor = h.add_user(admin, "mona", "monitor")
    body = {
        "url": "https://hooks.example.com/vg",
        "event_types": ["anomaly", "session"],
        "min_level": "medium",
    }
    assert h.client.post("/api/v1/webhooks", headers=monitor, json=body).status_code == 403
    created = h.client.post("/api/v1/webhooks", headers=admin, json=body).json()
    secret = created["secret"]
    assert len(secret) >= 32
    listed = h.client.get("/api/v1/webhooks", headers=admin).json()
    assert "secret" not in listed[0]
    assert listed[0]["event_types"] == ["anomaly", "session"]

    result = h.client.post(f"/api/v1/webhooks/{created['id']}/test", headers=admin).json()
    assert (result["delivered"], result["status_code"], result["error"]) == (True, 200, None)
    request = h.transport_calls[-1]
    assert _verify(request, secret)
    assert request.headers["X-VisionGuard-Event"] == "session"
    payload = json.loads(request.content)
    assert payload["delivery_id"]
    assert payload["message"] == "VisionGuard test delivery"

    patched = h.client.patch(
        f"/api/v1/webhooks/{created['id']}",
        headers=admin,
        json={"is_active": False, "min_level": "high", "event_types": ["anomaly"]},
    ).json()
    assert (patched["is_active"], patched["min_level"], patched["event_types"]) == (
        False,
        "high",
        ["anomaly"],
    )
    assert h.client.delete(f"/api/v1/webhooks/{created['id']}", headers=admin).status_code == 204
    for verb in ("patch", "delete", "post"):
        suffix = "/test" if verb == "post" else ""
        kwargs = {"json": {"is_active": True}} if verb == "patch" else {}
        r = getattr(h.client, verb)(f"/api/v1/webhooks/{created['id']}{suffix}", headers=admin, **kwargs)
        assert r.status_code == 404


def test_webhooks_receive_signed_events_with_level_filter(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(Script(live_frames=10_000, phone_frames=range(5, 200)))
    admin = h.register_admin()
    hook = h.client.post(
        "/api/v1/webhooks",
        headers=admin,
        json={
            "url": "https://hooks.example.com/a",
            "event_types": ["anomaly", "session", "activity"],
            "min_level": "high",
        },
    ).json()
    sid = h.client.post(
        "/api/v1/sessions", headers=admin, json={"source_type": "webcam", "rules_profile": "exam_strict"}
    ).json()["id"]
    h.wait_for(lambda: any(r.headers["X-VisionGuard-Event"] == "anomaly" for r in h.transport_calls))
    h.client.patch(f"/api/v1/sessions/{sid}", headers=admin, json={"status": "completed"})
    h.wait_for(lambda: any(json.loads(r.content).get("event") == "ended" for r in h.transport_calls))
    for request in h.transport_calls:
        assert _verify(request, hook["secret"])
        event = json.loads(request.content)
        if event["type"] == "anomaly":
            assert event["level"] == "high"
        if event["type"] == "activity":
            assert event["changed"] is True
    stored = h.client.get("/api/v1/webhooks", headers=admin).json()[0]
    h.wait_for(lambda: h.client.get("/api/v1/webhooks", headers=admin).json()[0]["last_status"] == 200)
    assert stored["failure_count"] == 0


def test_webhook_retries_then_counts_failures(make_harness: Callable[..., Harness]) -> None:
    attempts: list[int] = []

    def flaky(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(503)

    h = make_harness(webhook_handler=flaky, webhook_max_retries=2)
    admin = h.register_admin()
    hook = h.client.post(
        "/api/v1/webhooks",
        headers=admin,
        json={"url": "https://hooks.example.com/b", "event_types": ["session"]},
    ).json()
    h.client.post(
        "/api/v1/sessions", headers=admin, json={"source_type": "webcam", "rules_profile": "exam_strict"}
    )

    def failed_once() -> bool:
        listed = h.client.get("/api/v1/webhooks", headers=admin).json()
        return bool(listed[0]["failure_count"] >= 1)

    h.wait_for(failed_once)
    assert len(attempts) >= 3  # 1 try + 2 retries for the first delivery
    assert h.client.get("/api/v1/webhooks", headers=admin).json()[0]["last_status"] == 503
    test = h.client.post(f"/api/v1/webhooks/{hook['id']}/test", headers=admin).json()
    assert test["delivered"] is False
    reenabled = h.client.patch(
        f"/api/v1/webhooks/{hook['id']}", headers=admin, json={"is_active": True}
    ).json()
    assert reenabled["failure_count"] == 0


def test_webhook_ssrf_guard(make_harness: Callable[..., Harness]) -> None:
    h = make_harness(webhook_allow_private_targets=False)
    admin = h.register_admin()
    for url in ("http://127.0.0.1:8000/x", "http://localhost/x", "http://10.0.0.5/x", "http://[::1]/x"):
        r = h.client.post("/api/v1/webhooks", headers=admin, json={"url": url, "event_types": ["anomaly"]})
        assert (r.status_code, r.json()["code"]) == (422, "unsafe_target"), url
    r = h.client.post(
        "/api/v1/webhooks", headers=admin, json={"url": "ftp://example.com", "event_types": ["anomaly"]}
    )
    assert r.status_code == 422


def test_health_and_readiness(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    assert h.client.get("/healthz").json() == {"status": "ok"}
    degraded = h.client.get("/readyz")
    assert degraded.status_code == 503
    assert degraded.json()["db"] == "ok"
    assert degraded.json()["redis"] == "ok"
    assert degraded.json()["models"] == {"pose": "missing", "face": "missing", "objects": "missing"}
    models = h.settings.models_dir
    models.mkdir(parents=True, exist_ok=True)
    objects = f"{h.settings.object_model}.onnx"
    for name in (f"pose_landmarker_{h.settings.pose_model}.task", "face_landmarker.task", objects):
        (models / name).write_bytes(b"x")
    ready = h.client.get("/readyz")
    assert (ready.status_code, ready.json()["status"]) == (200, "ok")


def test_openapi_and_cors(make_harness: Callable[..., Harness]) -> None:
    h = make_harness()
    spec = h.client.get("/openapi.json").json()
    assert "/api/v1/sessions/{session_id}/timeline" in spec["paths"]
    preflight = h.client.options(
        "/api/v1/auth/login",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"},
    )
    assert preflight.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert h.client.get("/api/v1/nope").json()["code"] == "not_found"
