"""Staging release control at the API boundary (VG-03): /readyz and POST /sessions.

Only with ``release_staging_dir`` set; the other API tests cover the default (off)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from backend.pipeline.manager import build_perceptor
from tests.test_api.conftest import Harness
from tests.test_model_release.staging_helpers import BASE, NS, make_staging


def test_readyz_reports_the_staging_release(make_harness: Callable[..., Harness], tmp_path: Path) -> None:
    assert "release" not in make_harness().client.get("/readyz").json()  # off by default
    staging_dir = tmp_path / "staging"
    h = make_harness(release_staging_dir=staging_dir)
    release = h.client.get("/readyz").json()["release"]
    assert release["status"] == "error"
    assert "no staging state in staging" in release["detail"]
    make_staging(staging_dir)
    expected = {"namespace": NS, "generation": 1, "active": BASE}
    # The release verifies, but the native hand landmarker it needs is not installed.
    assert h.client.get("/readyz").json()["release"] == {
        "status": "error",
        **expected,
        "hand_landmarker": "missing",
    }
    models = h.settings.models_dir
    models.mkdir(parents=True, exist_ok=True)
    objects = f"{h.settings.object_model}.onnx"
    names = (
        "hand_landmarker.task",
        f"pose_landmarker_{h.settings.pose_model}.task",
        "face_landmarker.task",
        objects,
    )
    for name in names:
        (models / name).write_bytes(b"x")
    ready = h.client.get("/readyz")
    assert (ready.status_code, ready.json()["status"]) == (200, "ok")
    assert ready.json()["release"] == {"status": "ok", **expected, "hand_landmarker": "ok"}


def test_a_session_whose_release_cannot_bind_fails_with_503(
    make_harness: Callable[..., Harness], tmp_path: Path
) -> None:
    h = make_harness(release_staging_dir=tmp_path / "staging")  # never bootstrapped
    assert h.manager is not None
    h.manager.perceptor_factory = build_perceptor  # the production default; the harness scripts one
    admin = h.register_admin()
    body = {"source_type": "webcam", "source_id": "0", "rules_profile": "exam_strict"}
    r = h.client.post("/api/v1/sessions", headers=admin, json=body)
    assert (r.status_code, r.json()["code"]) == (503, "release_not_ready")
    assert "staging state unavailable" in r.json()["detail"]
    errored = h.client.get("/api/v1/sessions?status=error", headers=admin).json()
    assert errored["total"] == 1
    assert "staging state unavailable" in errored["items"][0]["error_message"]
    assert h.manager.active_ids() == []
