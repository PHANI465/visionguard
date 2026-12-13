"""The VG-04 operator commands: shadow-replay, ack, rollback --signal, make-clip, drill."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.config import Settings
from backend.model_release.replay import operator_log
from scripts import model_release
from tests.test_model_release.staging_helpers import (
    BASE,
    DEGRADED,
    FIXTURE,
    NS,
    PASS,
    NativeStandIns,
    install_native_stand_ins,
    make_staging,
    write_video,
)
from tests.test_model_release.test_shadow_staging import TEST_LATENCY_FLOOR_MS, small_policy

PEACE = FIXTURE.case_ids.index("fx1-peace-right-r+0-4x3")


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    code = model_release.main(list(argv))
    return code, capsys.readouterr().out


@pytest.fixture
def stand_ins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> NativeStandIns:
    native = install_native_stand_ins(monkeypatch)
    monkeypatch.setattr(
        model_release,
        "get_settings",
        lambda: Settings(models_dir=tmp_path / "models", people_tracking_enabled=False, audio_enabled=False),
    )
    return native


def test_offline_shadow_replays_and_their_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = make_staging(tmp_path / "staging")
    s = str(env.root)
    code, out = run(capsys, "shadow-replay", "--source", "fixture", "--state-dir", s, "--candidate", PASS)
    assert code == 0, out
    assert "HEALTH      HEALTHY" in out
    assert "quality     shadow  acc 1.000 macroF1 1.000" in out
    assert "slice       side: left n=60" in out
    (saved,) = (env.root / "monitoring" / "reports").glob("*.json")
    report = json.loads(saved.read_text(encoding="utf-8"))
    assert report["active"]["ref"] == BASE
    assert report["shadow"]["ref"] == PASS
    assert operator_log(env.root) == []  # healthy: no signal

    code, out = run(capsys, "shadow-replay", "--source", "fixture", "--state-dir", s, "--candidate", DEGRADED)
    assert code == model_release.EXIT_HEALTH["watch"]
    assert "HEALTH      WATCH  (disagreement)" in out
    code, out = run(capsys, "shadow-replay", "--source", "fixture", "--state-dir", s, "--limit", "20")
    assert code == model_release.EXIT_HEALTH["insufficient_evidence"]
    assert "check       latency_p95          n/a" in out

    out_file = tmp_path / "offline.json"
    store = str(env.root / "releases")
    code, out = run(
        capsys, "shadow-replay", "--source", "fixture", "--store", store, "--active", BASE,
        "--candidate", PASS, "--out", str(out_file),
    )  # fmt: skip
    assert code == 0
    assert json.loads(out_file.read_text(encoding="utf-8"))["mode"] == "offline"

    refusals = [
        (["--candidate", PASS, "--against-previous"], "not both"),
        (["--against-previous"], "no previous release"),
        (["--source", "video"], "needs --state-dir and --video"),
        (["--candidate", "gesture-fixture@missing-1"], "missing-1"),
    ]
    for extra, message in refusals:
        argv = ["shadow-replay", "--state-dir", s, *extra]
        if "--source" not in extra:
            argv = [*argv, "--source", "fixture"]
        if extra[:2] == ["--source", "video"]:
            argv = ["shadow-replay", "--source", "video", "--video", "x.mp4"]
        code, out = run(capsys, *argv)
        assert code == model_release.EXIT_REFUSED, (extra, out)
        assert message in out
    code, out = run(capsys, "shadow-replay", "--source", "fixture", "--store", store)
    assert code == model_release.EXIT_REFUSED
    assert "no active release" in out


def test_a_video_shadow_replay_compares_the_product_and_raises_a_signal(
    stand_ins: NativeStandIns, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stand_ins.case = PEACE  # the degraded shadow calls it a middle finger
    env = make_staging(tmp_path / "staging")
    s = str(env.root)
    small_policy(tmp_path)
    video = str(write_video(tmp_path / "clip.mp4", frames=60, fps=10))
    common = ["shadow-replay", "--source", "video", "--video", video, "--state-dir", s]
    code, out = run(
        capsys, *common, "--candidate", DEGRADED, "--compare-disabled", "--control",
        "--monitor-policy", str(tmp_path / "monitor_test.json"),
    )  # fmt: skip
    assert code == model_release.EXIT_HEALTH["alarm"], out
    assert "SIDE EFFECTS none: the product stream is identical with the shadow on and off" in out
    assert "CONTROL     shadow off twice: product stream identical, detector geometry identical" in out
    assert "HEALTH      ALARM  (disagreement)" in out
    assert "SIGNAL      signal   #1" in out
    (saved,) = (env.root / "monitoring" / "reports").glob("*.json")
    report = json.loads(saved.read_text(encoding="utf-8"))
    assert report["side_effect_check"]["identical"] is True
    assert report["session"]["product"]["overlay_gestures"] == {"peace": 30}

    code, out = run(capsys, "status", "--state-dir", s)
    assert "monitoring  1 operator signals, 0 decisions" in out
    code, out = run(capsys, "ack", "--state-dir", s, "--signal", "9", "--decision", "keep", "--note", "x")
    assert code == model_release.EXIT_REFUSED
    assert "no operator signal #9" in out
    code, out = run(
        capsys,
        "ack",
        "--state-dir",
        s,
        "--signal",
        "1",
        "--decision",
        "keep",
        "--note",
        "candidate stays out",
    )
    assert code == 0
    assert "decision #2" in out
    assert "keep for signal #1: candidate stays out" in out
    code, out = run(
        capsys, "rollback", "--state-dir", s, "--namespace", NS, "--expected-generation", "1",
        "--operation-id", "rb-x", "--signal", "7",
    )  # fmt: skip
    assert code == model_release.EXIT_REFUSED
    assert "no operator signal #7" in out
    code, out = run(capsys, *common, "--against-previous")
    assert code == model_release.EXIT_REFUSED
    missing = tmp_path / "nothing"
    code, out = run(
        capsys, "shadow-replay", "--source", "video", "--video", video, "--state-dir", str(missing)
    )
    assert code == model_release.EXIT_REFUSED


def test_the_drill_detects_rolls_back_and_verifies(
    stand_ins: NativeStandIns, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    small_policy(tmp_path)  # writes monitor_test.json
    video = str(write_video(tmp_path / "clip.mp4", frames=60, fps=10))
    s = tmp_path / "drill"
    policy = str(tmp_path / "monitor_test.json")
    argv = [
        "drill", "--state-dir", str(s), "--video", video, "--monitor-policy", policy,
        "--latency-ms", str(2 * TEST_LATENCY_FLOOR_MS), "--error-every", "2",
    ]  # fmt: skip
    code, out = run(capsys, *argv)
    assert code == 0, out
    assert "HEALTH      ALARM  (active_error_rate; latency_p95)" in out
    assert "DECISION    decision #2" in out
    assert "answers     operator signal #1 (active_error_rate, latency_p95)" in out
    assert "RESULT      RECOVERED" in out
    summary = json.loads((s / "monitoring" / "reports" / "04-drill-summary.json").read_text(encoding="utf-8"))
    assert summary["versions"]["pre_activation_session"] == BASE
    assert summary["versions"]["incident_session"] == PASS
    assert summary["versions"]["post_rollback_session"] == BASE
    assert summary["health"] == {
        "pre_activation_shadow": "healthy",
        "incident": "alarm",
        "post_rollback": "healthy",
    }
    assert summary["injected_vs_observed"]["error_rate"] == {"injected": 0.5, "observed_active": 0.5}
    observed = summary["injected_vs_observed"]["latency_ms"]["observed_p95_delta_vs_previous"]
    # Clears the alarm floor even when noise inflates the previous release's p95; requiring the
    # full injected value made the test fail on a loaded machine (2.9 ms observed for 3 injected).
    assert observed >= TEST_LATENCY_FLOOR_MS
    assert summary["incident"]["duration_s_monotonic"] >= 0

    code, out = run(capsys, "status", "--state-dir", str(s))
    assert "generation  3" in out
    assert "answers     operator signal #1" in out
    assert "monitoring  1 operator signals, 1 decisions" in out

    code, out = run(capsys, *argv)
    assert code == model_release.EXIT_REFUSED
    assert "pass --fresh" in out
    code, out = run(capsys, *argv, "--fresh")
    assert code == 0, out
    other = tmp_path / "not-staging"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    code, out = run(capsys, *[a if a != str(s) else str(other) for a in argv], "--fresh")
    assert code == model_release.EXIT_REFUSED
    assert "no state.sqlite3" in out
    assert (other / "keep.txt").is_file()


def test_the_drill_evidence_names_a_clean_commit_in_a_clean_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VG-05: in a fresh clone the drill's own gate evidence said ``<sha>+dirty``, because the
    drill wrote its releases before its staging directory ignored itself in git."""
    empty = tmp_path / "gitconfig"
    empty.write_bytes(b"")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))  # hermetic: no user hooks, signing, identity
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    git = ["git", "-C", str(checkout), "-c", "user.name=vg", "-c", "user.email=vg@example.invalid"]
    (checkout / "README.md").write_bytes(b"clean checkout\n")
    for step in (["init", "-q"], ["add", "README.md"], ["commit", "-q", "-m", "init"]):
        subprocess.run([*git, *step], check=True, capture_output=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    monkeypatch.setattr(model_release, "ROOT_DIR", checkout)  # git_commit() runs git here
    assert model_release.git_commit() == head.stdout.strip()

    args = argparse.Namespace(
        state_dir=checkout / "data" / "staging" / "drill",
        monitor_policy=None,
        profile="exam_strict",
        latency_ms=25.0,
        error_every=4,
    )
    evidence = model_release.Drill(args).setup()  # releases, gate evidence, bootstrap
    report = json.loads(evidence.read_text(encoding="utf-8"))["report"]
    assert report["origin_commit"] == head.stdout.strip()
    assert model_release.git_commit() == head.stdout.strip()  # the drill directory stays out of git


def test_make_clip_builds_a_deterministic_replay_clip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rng = np.random.default_rng(0)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    cv2.imwrite(str(a), rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
    cv2.imwrite(str(b), rng.integers(0, 255, (40, 60, 3), dtype=np.uint8))  # resized to the first
    clips = []
    for name in ("one.mp4", "two.mp4"):
        out_path = tmp_path / name
        code, out = run(
            capsys, "make-clip", "--segment", f"{a}:1", "--segment", "blank:0.4", "--segment", f"{b}:1",
            "--out", str(out_path),
        )  # fmt: skip
        assert code == 0
        assert "clip        12 frames 64x48 at 5 fps (a.png 1s, blank 0.4s, b.png 1s)" in out
        clips.append(out.splitlines()[-1])
    assert clips[0] == clips[1]
    capture = cv2.VideoCapture(str(tmp_path / "one.mp4"))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    capture.release()
    with pytest.raises(SystemExit):
        model_release.main(["make-clip", "--segment", "blank:1", "--out", str(tmp_path / "x.mp4")])
    with pytest.raises(SystemExit):
        model_release.main(["make-clip", "--segment", "nocolon", "--out", str(tmp_path / "x.mp4")])
    with pytest.raises(SystemExit):
        model_release.main(
            ["make-clip", "--segment", f"{tmp_path / 'none.png'}:1", "--out", str(tmp_path / "x.mp4")]
        )
