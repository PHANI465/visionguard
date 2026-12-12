"""The VG-03 operator commands: status, bootstrap, activate, rollback, probe-session."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.config import Settings
from backend.model_release import staging
from scripts import model_release
from tests.test_model_release.staging_helpers import (
    BASE,
    DEGRADED,
    NS,
    PASS,
    expected,
    install_native_stand_ins,
    make_staging,
    write_video,
)


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    code = model_release.main(list(argv))
    return code, capsys.readouterr().out


def test_operator_sequence_and_status(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    env = make_staging(tmp_path / "staging", bootstrap=False)
    s = str(env.root)
    common = ["--state-dir", s, "--namespace", NS]
    code, out = run(capsys, "bootstrap", *common, "--release", BASE, "--operation-id", "boot-1")
    assert code == 0
    assert "applied     bootstrap" in out
    assert "start a NEW session" in out
    activate = ["activate", *common, "--expected-generation", "1"]
    code, out = run(
        capsys, *activate, "--release", DEGRADED, "--evidence", str(env.failing), "--operation-id", "act-bad"
    )
    assert code == model_release.EXIT_REFUSED
    assert "refused     gate decision is fail (macro_f1" in out
    assert f"unchanged   generation 1, active {BASE}" in out
    good = [*activate, "--release", PASS, "--evidence", str(env.passing), "--operation-id", "act-1"]
    code, out = run(capsys, *good)
    assert code == 0
    assert "evidence    pass (fixture), authorizes fixture-staging" in out
    code, out = run(capsys, *good)
    assert code == 0
    assert "unchanged   operation act-1 was already applied; nothing changed" in out
    code, out = run(capsys, "rollback", *common, "--expected-generation", "2", "--operation-id", "rb-1")
    assert code == 0
    assert f"rolled back {PASS}" in out

    code, out = run(capsys, "status", "--state-dir", s)
    assert code == 0
    for line in (
        "namespace   fixture-staging  (vg-staging-state/1)",
        "generation  3",
        f"active      {BASE}  manifest 968c3edd8ee96566",
        "previous    -  manifest -",
        "last event  #3 rollback  generation 2 -> 3  operation rb-1",
        "history     3 applied, 1 refused",
        f"            last refusal #1 activate {DEGRADED}: gate decision is fail",
        "sessions    0 loads",
    ):
        assert line in out, line
    assert str(tmp_path) not in out
    code, out = run(capsys, "status", "--state-dir", s, "--json")
    dump = json.loads(out)
    assert dump["pointer"]["generation"] == 3
    assert [e["action"] for e in dump["events"]] == ["bootstrap", "activate", "rollback"]
    assert dump["meta"]["namespace"] == NS


def test_commands_on_a_missing_state(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = str(tmp_path / "missing")
    code, out = run(capsys, "status", "--state-dir", missing)
    assert code == model_release.EXIT_REFUSED
    assert "no state    no staging state in missing" in out
    code, out = run(
        capsys, "rollback", "--state-dir", missing, "--namespace", NS, "--expected-generation", "0",
        "--operation-id", "rb",
    )  # fmt: skip
    assert code == model_release.EXIT_REFUSED
    assert "unchanged   no staging state exists" in out


def test_a_corrupt_active_artifact_is_restored_by_deleting_it_and_re_registering(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = make_staging(tmp_path / "staging")
    artifact = env.artifact(BASE)
    artifact.chmod(0o644)
    artifact.write_bytes(b"\0" * artifact.stat().st_size)
    assert staging.readiness(env.root)["status"] == "error"
    releases = str(env.root / "releases")
    code, out = run(capsys, "fixture-models", "--store", releases)
    assert code == 3
    assert "refused: stored artifact 8db8e21bc0f3 is corrupt; refusing to overwrite it" in out
    artifact.unlink()
    code, out = run(capsys, "fixture-models", "--store", releases)
    assert code == 0
    assert staging.readiness(env.root)["status"] == "ok"
    assert env.state.pointer().generation == 1


def test_probe_session_reports_the_bound_and_observed_release(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    install_native_stand_ins(monkeypatch)
    monkeypatch.setattr(
        model_release,
        "get_settings",
        lambda: Settings(models_dir=tmp_path / "models", people_tracking_enabled=False, audio_enabled=False),
    )
    video = str(write_video(tmp_path / "clip.mp4"))
    env = make_staging(tmp_path / "staging")
    code, out = run(capsys, "probe-session", "--state-dir", str(env.root), "--video", video)
    assert code == 0, out
    prediction = expected(env.model(BASE))
    assert f"bound       {BASE}  generation 1  manifest 968c3edd8ee96566" in out
    assert f"observed {prediction.name} {prediction.confidence:.4f} ({prediction.gesture.value})" in out
    (load,) = env.state.loads()
    assert load.session_id is not None
    assert load.session_id in out

    code, out = run(capsys, "probe-session", "--state-dir", str(tmp_path / "missing"), "--video", video)
    assert code == model_release.EXIT_NOT_READY
    assert "not ready   staging state unavailable" in out
    artifact = env.artifact(BASE)
    artifact.chmod(0o644)
    artifact.write_bytes(b"\0" * artifact.stat().st_size)
    code, out = run(capsys, "probe-session", "--state-dir", str(env.root), "--video", video)
    assert code == model_release.EXIT_NOT_READY
    assert "failed  " in out
    assert "do not match their digest" in out
