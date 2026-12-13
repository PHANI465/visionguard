"""Shadow replay on the staging session path (VG-04), with the native models stood in.

The hand backend, the bound and shadow gesture models, ``StagedPerceptor``,
``PipelineManager.start``, ``SessionRunner``, the anomaly scorer and the rule profile are the
production code. The product's output is everything the session emits to its event sink: the
only route to the database, the WebSocket, webhooks and alerts.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from backend.anomaly.profiles import load_builtin_profiles
from backend.config import Settings
from backend.core.types import HandGesture
from backend.hands.learned import GesturePrediction, Points
from backend.model_release import replay as replay_module
from backend.model_release import shadow as shadow_module
from backend.model_release import staging
from backend.model_release.replay import Injection, StagingRun, replay_staging
from backend.model_release.runtime import ObservedGestures
from backend.model_release.shadow import MonitorPolicy, ShadowAggregator, ShadowTap, load_monitor_policy
from backend.model_release.spec import load_spec
from backend.model_release.state import RefusedError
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

SPEC = load_spec()
POLICY_FILE = Path(shadow_module.__file__).parent / "policies" / "monitor_v1.json"
PEACE = FIXTURE.case_ids.index("fx1-peace-right-r+0-4x3")
EXAM = load_builtin_profiles(Settings().rules_dir)["exam_strict"]  # has the rude_gesture rule
# The test policy's latency floor. Test windows hold only a few samples, so a window's p95 is
# close to its slowest call, and one stalled call on a loaded machine adds several ms: with a
# 2 ms floor, VG-05 saw healthy replays read watch or alarm with no fault injected. Tests that
# inject latency inject twice this. The pinned monitor_v1 policy (5 ms, 20 samples) is unchanged.
TEST_LATENCY_FLOOR_MS = 20.0


@pytest.fixture
def native(monkeypatch: pytest.MonkeyPatch) -> NativeStandIns:
    return install_native_stand_ins(monkeypatch)


def small_policy(tmp_path: Path) -> MonitorPolicy:
    """The pinned policy with 1 s windows and small minimums, so short test clips have windows."""
    raw = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
    raw["windows"] = {
        "window_s": 1.0,
        "min_window_samples": 3,
        "min_total_samples": 6,
        "alarm_after_windows": 2,
    }
    raw["checks"]["latency_p95_delta_min_ms"] = TEST_LATENCY_FLOOR_MS
    path = tmp_path / "monitor_test.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return load_monitor_policy(path)


def settings_for(tmp_path: Path) -> Settings:
    return Settings(models_dir=tmp_path / "models", people_tracking_enabled=False, audio_enabled=False)


def run(
    root: Path, video: Path, tmp_path: Path, policy: MonitorPolicy | None = None, **kw: Any
) -> StagingRun:
    return replay_staging(
        root,
        video,
        settings_for(tmp_path),
        policy or load_monitor_policy(),
        SPEC,
        profile=EXAM,
        fps=5,
        timeout=60,
        **kw,
    )


def rude_alerts(result: StagingRun) -> int:
    return sum("rude_gesture" in a["flags"] for a in result.product["anomalies"])


def test_a_shadow_release_never_reaches_the_product(native: NativeStandIns, tmp_path: Path) -> None:
    native.case = PEACE  # the degraded release calls this hand a middle finger
    env = make_staging(tmp_path / "staging")
    video = write_video(tmp_path / "clip.mp4", frames=40, fps=10)  # 20 frames at 5 fps, 4 s

    off = run(env.root, video, tmp_path, shadow_enabled=False)
    on = run(env.root, video, tmp_path, shadow_ref=DEGRADED)
    assert off.report is None
    assert on.report is not None
    assert on.product == off.product  # every event, field by field (digests included)
    assert on.product["overlay_gestures"] == {"peace": 20}
    assert rude_alerts(on) == 0
    totals = on.report["totals"]
    assert totals["shadow"]["output_mix"]["middle_finger"]["count"] == 20
    assert totals["disagreement"]["rate"] == 1.0
    assert [x.ref for x in env.state.loads()] == [BASE, BASE]  # the shadow is never bound or loaded

    # A shadow release that fails on every call changes nothing either.
    broken = run(env.root, video, tmp_path, shadow_ref=DEGRADED, injection=Injection(DEGRADED, 0.0, 1))
    assert broken.product == off.product
    assert broken.report is not None
    assert broken.report["totals"]["missing_pairs"] == {"shadow_failed": 20}
    assert broken.report["totals"]["shadow"]["error_kinds"] == {"InjectedFaultError": 20}

    # Control: the same frames with the degraded release ACTIVE do raise the alert, so the
    # zero above is the shadow being contained, not an alert path that cannot fire.
    control = make_staging(tmp_path / "control", bootstrap=False)
    staging.bootstrap(control.root, NS, DEGRADED, "boot-degraded")
    alerted = run(control.root, video, tmp_path, shadow_enabled=False)
    assert alerted.product["overlay_gestures"] == {"middle_finger": 20}
    assert rude_alerts(alerted) >= 1


def test_an_injected_fault_after_activation_alarms_against_the_previous_release(
    native: NativeStandIns, tmp_path: Path
) -> None:
    env = make_staging(tmp_path / "staging")
    staging.activate(env.root, NS, PASS, env.passing, 1, "act-1")
    video = write_video(tmp_path / "clip.mp4", frames=60, fps=10)  # 30 frames, 6 s
    policy = small_policy(tmp_path)
    result = run(env.root, video, tmp_path, policy, against_previous=True, injection=Injection(PASS, 0.0, 2))
    report = result.report
    assert report is not None
    assert (report["subject"], report["active"]["ref"], report["shadow"]["ref"]) == ("active", PASS, BASE)
    assert report["health"]["status"] == "alarm"
    assert report["health"]["reasons"] == ["active_error_rate"]
    assert report["totals"]["active"]["error_kinds"] == {"InjectedFaultError": 15}
    assert report["injected"] == {
        "ref": PASS,
        "latency_ms": 0.0,
        "error_every": 2,
        "expected_error_rate": 0.5,
    }
    # The fault is in the product path this time: the hands branch saw it.
    assert result.branch_failures["hands"] == 15
    assert sum(result.product["overlay_gestures"].values()) == 15

    healthy = run(env.root, video, tmp_path, policy, against_previous=True)
    assert healthy.report is not None
    assert healthy.report["health"]["status"] == "healthy"

    with pytest.raises(ValueError, match="not both"):
        run(env.root, video, tmp_path, policy, shadow_ref=BASE, against_previous=True)
    staging.rollback(env.root, NS, 2, "rb-1")
    with pytest.raises(RefusedError, match="no previous release"):
        run(env.root, video, tmp_path, policy, against_previous=True)
    with pytest.raises(RefusedError, match="shadow release not usable"):
        run(env.root, video, tmp_path, policy, shadow_ref="gesture-fixture@missing-9")


class Raising:
    def predict(self, landmarks: Points, aspect: float) -> GesturePrediction:
        raise RuntimeError("model failed")


def test_the_gesture_boundary_reports_active_failures_and_re_raises(tmp_path: Path) -> None:
    env = make_staging(tmp_path / "staging")
    state, release = staging.bind_active(env.root)
    points = FIXTURE.points[PEACE]
    plain = ObservedGestures(release, state)
    assert plain.predict(points, 4 / 3) == release.model.predict(points, 4 / 3)

    aggregator = ShadowAggregator(
        load_monitor_policy(), shadow=False, subject="active", labels=SPEC.labels, critical=SPEC.critical
    )
    watched = ObservedGestures(release, state, ShadowTap(aggregator))
    first = watched.predict(points, 4 / 3)
    assert first.gesture == HandGesture.PEACE
    watched.model = Raising()
    with pytest.raises(RuntimeError, match="model failed"):
        watched.predict(points, 4 / 3)
    assert (aggregator.attempted, aggregator.active.errors) == (2, 1)
    assert aggregator.active.error_kinds == {"RuntimeError": 1}


def _imports(module: object) -> set[str]:
    tree = ast.parse(Path(str(getattr(module, "__file__", ""))).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_monitoring_code_holds_no_product_service() -> None:
    """The class/service boundary: nothing in shadow or replay can write session data, send a
    webhook or raise an alert, because it imports none of the services that do."""
    forbidden = (
        "backend.events",
        "backend.db",
        "backend.api",
        "httpx",
        "sqlalchemy",
        "backend.pipeline.recording",
    )
    for module in (shadow_module, replay_module):
        found = {name for name in _imports(module) if name.startswith(forbidden)}
        assert not found, f"{module} imports {found}"
    tap = ShadowTap(
        ShadowAggregator(
            load_monitor_policy(), shadow=False, subject="active", labels=SPEC.labels, critical=SPEC.critical
        )
    )
    assert set(vars(tap)) == {"aggregator", "shadow", "frame_ts", "tap_failures"}


def test_a_rollback_records_the_signal_it_answers(tmp_path: Path) -> None:
    env = make_staging(tmp_path / "staging")
    staging.activate(env.root, NS, PASS, env.passing, 1, "act-1")
    signal = {"signal_id": 1, "report_sha256": "ab" * 32, "reasons": ["active_error_rate"], "signal_utc": "t"}
    event, repeated = staging.rollback(env.root, NS, 2, "rb-1", signal=signal)
    assert not repeated
    assert event.evidence["signal"] == signal
    assert event.evidence["rolled_back"] == PASS
    again, repeated = staging.rollback(env.root, NS, 2, "rb-1", signal=signal)
    assert repeated
    assert again.event_id == event.event_id
    with pytest.raises(RefusedError, match="different request"):
        staging.rollback(env.root, NS, 2, "rb-1", signal=signal | {"signal_id": 2})
    with pytest.raises(RefusedError, match="different request"):
        staging.rollback(env.root, NS, 2, "rb-1")
