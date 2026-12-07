from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from backend.anomaly.baseline import GaussianBaseline
from backend.anomaly.profiles import load_builtin_profiles
from backend.anomaly.rules import RuleEngine
from backend.anomaly.scorer import HybridAnomalyScorer
from backend.config import Settings
from backend.core.features import BASELINE_INDICES, FEATURE_DIM
from backend.core.rules import Op, Rule, RuleProfile
from backend.core.testing import make_fused
from backend.core.types import ActivityLabel, SeverityLevel, Signals


def phone(severity: float = 0.6, **options: float) -> Rule:
    return Rule(id="phone", signal="phone_visible", op=Op.EQ, value=True, severity=severity, **options)


def test_duration_cooldown_and_maximum() -> None:
    rules = [
        phone(min_duration_s=2, cooldown_s=5),
        Rule(id="talk", signal="activity", op=Op.EQ, value="talking", severity=0.8),
        Rule(id="pitch", signal="head_pitch_deg", op=Op.NE, value=0, severity=1),
        phone().model_copy(update={"id": "disabled", "enabled": False}),
    ]
    engine = RuleEngine(RuleProfile(name="test", rules=rules))
    on = Signals(phone_visible=True)
    assert engine.update(on, None, 0).active == []
    assert engine.update(on, None, 1.9).score == 0
    both = engine.update(on, ActivityLabel.TALKING, 2)
    assert (both.active, both.newly_active, both.score) == (["phone", "talk"], ["phone", "talk"], 0.8)
    assert engine.update(on, None, 2.5).newly_active == []
    assert engine.update(Signals(), None, 3).active == []
    engine.update(on, None, 3.5)
    suppressed = engine.update(on, None, 5.5)
    assert (suppressed.active, suppressed.newly_active) == (["phone"], [])
    engine.update(Signals(), None, 6)
    engine.update(on, None, 7)
    assert engine.update(on, None, 9).newly_active == ["phone"]


@pytest.mark.parametrize(
    ("op", "value", "matches"),
    [
        (Op.LT, 3, True),
        (Op.LTE, 2, True),
        (Op.GT, 1, True),
        (Op.GTE, "2", True),
        (Op.NE, 2, False),
        (Op.EQ, 2.0, True),
        (Op.GTE, "two", False),
    ],
)
def test_numeric_ops(op: Op, value: int | float | str, matches: bool) -> None:
    rule = Rule(id="people", signal="person_count", op=op, value=value, severity=1)
    engine = RuleEngine(RuleProfile(name="test", rules=[rule]))
    assert bool(engine.update(Signals(person_count=2), None, 0).score) == matches


def test_clean_baseline_acceptance() -> None:
    baseline = GaussianBaseline(30)
    rng = np.random.default_rng(11)
    base = make_fused()

    def sample(ts: float, shift: float = 0) -> float:
        vector = rng.standard_normal(FEATURE_DIM).astype(np.float32)
        vector[list(BASELINE_INDICES[:3])] += shift
        return baseline.update(replace(base, timestamp=ts, vector=vector))

    # Exclude poisoned rule frames, then exactly 150 eligible samples in the extended calibration window.
    poisoned = replace(base, vector=np.full(FEATURE_DIM, 1000, dtype=np.float32))
    for i in range(50):
        baseline.update(replace(poisoned, timestamp=i / 5), active=True)
    for i in range(149):
        sample(10 + i / 5)
    assert not baseline.ready
    sample(40)
    assert baseline.ready
    assert baseline.progress == 1
    assert baseline.precision is not None
    assert np.linalg.cond(baseline.precision) < 5
    deviations = [sample(41 + i / 5) for i in range(3000)]
    assert np.mean(np.array(deviations) < 0.3) >= 0.97
    assert sample(700, 5) > 0.8
    assert baseline.update(make_fused(timestamp=701, pose_present=False)) == 0


def test_baseline_failure_and_profiles() -> None:
    baseline = GaussianBaseline(10, min_samples=3)
    for ts in (0, 10, 30, 40):
        assert baseline.update(make_fused(timestamp=ts, face_present=False)) == 0
    assert baseline.failed
    assert not baseline.ready
    assert "0 of 3" in str(baseline.reason)
    profiles = load_builtin_profiles(Settings().rules_dir)
    assert set(profiles) == {
        "exam_strict",
        "workspace_balanced",
        "self_track",
        "security_strict",
        "call_center",
    }
    personal = HybridAnomalyScorer(profiles["self_track"])
    for ts in (0, 25):
        result = personal.update(make_fused(timestamp=ts, eyes_closed=True), None)
    assert result.flags == ["eyes_closed"]
    assert result.score == 0
    assert not result.is_event


def test_ema_and_hysteresis_use_frame_time() -> None:
    profile = RuleProfile(name="test", rules=[phone(1)], ema_alpha=0.5, baseline_enabled=False)
    scorer = HybridAnomalyScorer(profile, nominal_fps=1)

    def tick(ts: float, visible: bool) -> tuple[float, SeverityLevel, bool]:
        result = scorer.update(make_fused(timestamp=ts, phone_visible=visible), None)
        return result.score, result.level, result.is_event

    assert tick(0, True) == (0.5, SeverityLevel.LOW, True)
    assert tick(2, True) == (0.875, SeverityLevel.HIGH, True)
    score, level, event = tick(2.15, False)
    assert 0.75 < score < 0.8
    assert level == SeverityLevel.HIGH
    assert not event
    assert tick(10, False)[1] == SeverityLevel.NONE
    scorer.reset()
    assert tick(11, True) == (0.5, SeverityLevel.LOW, True)


def test_per_level_cooldown_and_escalation() -> None:
    profile = RuleProfile(
        name="test",
        rules=[
            phone(0.4, cooldown_s=0),
            Rule(id="book", signal="book_visible", op=Op.EQ, value=True, severity=0.85, cooldown_s=0),
            Rule(id="ear", signal="hand_near_ear", op=Op.EQ, value=True, severity=0.4, cooldown_s=0),
        ],
        baseline_enabled=False,
        ema_alpha=1,
        event_cooldown_s=10,
    )

    def sequence(profile: RuleProfile) -> list[bool]:
        scorer = HybridAnomalyScorer(profile)
        return [
            scorer.update(
                make_fused(
                    timestamp=ts, phone_visible=bool(on), book_visible=bool(book), hand_near_ear=bool(ear)
                ),
                None,
            ).is_event
            for ts, on, book, ear in [
                (0, 1, 0, 0),
                (1, 1, 1, 0),
                (2, 0, 0, 0),
                (3, 1, 0, 0),
                (4, 1, 1, 0),
                (5, 1, 0, 0),
                (13, 1, 0, 1),
            ]
        ]

    assert sequence(profile) == [True, True, False, False, True, False, True]
    assert not any(sequence(profile.model_copy(update={"alerts_enabled": False})))


def test_sustained_baseline_shift_cannot_raise_medium_without_a_rule() -> None:
    scorer = HybridAnomalyScorer(RuleProfile(name="test", rules=[phone(0.9)], baseline_window_s=30))
    for i in range(155):
        scorer.update(make_fused(i, i / 5), None)
    for i in range(155, 200):
        result = scorer.update(make_fused(i, i / 5, slots={"pose_15_x": 5.0}), None)
        assert result.deviation_score > 0.99
        assert result.level in (SeverityLevel.NONE, SeverityLevel.LOW)
    for i in range(200, 210):
        result = scorer.update(make_fused(i, i / 5, phone_visible=True), None)
    assert result.level == SeverityLevel.HIGH


@pytest.mark.parametrize(
    "posture_change",
    [{"presence": "away"}, {"posture": "standing"}, {"camera_moved": True}, {"presence": "present"}],
)
def test_standing_and_leaving_the_seat_are_not_unusual_behaviour(posture_change: dict[str, object]) -> None:
    scorer = HybridAnomalyScorer(RuleProfile(name="test", rules=[], baseline_window_s=30))
    for i in range(155):
        scorer.update(make_fused(i, i / 5), None)
    moved = make_fused(155, 31, slots={"pose_15_x": 5.0}, **posture_change)
    deviation = scorer.update(moved, None).deviation_score
    assert deviation == (0.0 if posture_change != {"presence": "present"} else pytest.approx(1.0, abs=0.01))


@pytest.mark.parametrize(
    ("name", "label", "signal", "value", "duration", "flag", "level"),
    [
        # W4 severity table: a visible phone is medium, a call / second person / 30 s out of frame high.
        ("exam_strict", "phone_use", "phone_visible", True, 4, "phone_detected", SeverityLevel.MEDIUM),
        ("exam_strict", "phone_use", "phone_interaction", "calling", 3, "phone_call", SeverityLevel.HIGH),
        ("exam_strict", "multiple_people", "person_count", 2, 5, "second_person", SeverityLevel.HIGH),
        ("exam_strict", "focused_work", "down_glances", 3, 2, "suspicious_glancing", SeverityLevel.MEDIUM),
        ("exam_strict", "focused_work", "presence", "away", 12, "out_of_seat", SeverityLevel.MEDIUM),
        # Leaving the frame is out of seat first (medium at 10 s), out of frame (high) at 30 s.
        ("exam_strict", "focused_work", "presence", "absent", 12, "out_of_seat", SeverityLevel.MEDIUM),
        ("exam_strict", "focused_work", "presence", "absent", 32, "out_of_frame", SeverityLevel.HIGH),
        ("exam_strict", "absent", "eyes_closed", True, 7, "absent", SeverityLevel.LOW),
        ("exam_strict", "talking", "eyes_closed", True, 7, "talking", SeverityLevel.MEDIUM),
        ("workspace_balanced", "phone_use", "phone_visible", True, 62, "phone_use", SeverityLevel.LOW),
        ("self_track", "phone_use", "phone_visible", True, 62, "phone_use", SeverityLevel.NONE),
        (
            "security_strict",
            "focused_work",
            "unauthorized_device_visible",
            True,
            1,
            "unauthorized_device",
            SeverityLevel.HIGH,
        ),
        ("security_strict", "multiple_people", "person_count", 2, 3, "second_person", SeverityLevel.HIGH),
        ("security_strict", "absent", "eyes_closed", True, 7, "absent", SeverityLevel.LOW),
        ("security_strict", "focused_work", "presence", "absent", 32, "out_of_frame", SeverityLevel.HIGH),
        ("exam_strict", "focused_work", "subject_mismatch", True, 3, "subject_changed", SeverityLevel.HIGH),
        (
            "security_strict",
            "focused_work",
            "subject_mismatch",
            True,
            3,
            "subject_changed",
            SeverityLevel.HIGH,
        ),
        # W4 P3 hands and the framing gate: all medium.
        ("exam_strict", "focused_work", "ear_grip", True, 4, "phone_hidden_at_ear", SeverityLevel.MEDIUM),
        (
            "exam_strict",
            "focused_work",
            "hand_activity",
            "scrolling",
            4,
            "thumb_scrolling",
            SeverityLevel.MEDIUM,
        ),
        (
            "exam_strict",
            "focused_work",
            "hands_hidden_down",
            True,
            9,
            "hands_hidden_down",
            SeverityLevel.MEDIUM,
        ),
        ("exam_strict", "focused_work", "rude_gesture", True, 2, "rude_gesture", SeverityLevel.MEDIUM),
        ("security_strict", "focused_work", "rude_gesture", True, 2, "rude_gesture", SeverityLevel.MEDIUM),
        ("exam_strict", "focused_work", "camera_moved", True, 2, "camera_moved", SeverityLevel.MEDIUM),
        ("security_strict", "focused_work", "camera_moved", True, 2, "camera_moved", SeverityLevel.MEDIUM),
        ("call_center", "idle", "pose_present", True, 123, "idle", SeverityLevel.LOW),
        ("call_center", "absent", "eyes_closed", True, 123, "absent", SeverityLevel.MEDIUM),
        ("call_center", "multiple_people", "pose_present", True, 5, "multiple_people", SeverityLevel.MEDIUM),
        ("call_center", "focused_work", "eyes_closed", True, 22, "eyes_closed", SeverityLevel.MEDIUM),
    ],
)
def test_profile_streams(
    name: str, label: str, signal: str, value: object, duration: int, flag: str, level: SeverityLevel
) -> None:
    from backend.core.types import ActivityPrediction

    profile = load_builtin_profiles(Settings().rules_dir)[name]
    scorer = HybridAnomalyScorer(profile)
    prediction = ActivityPrediction(ActivityLabel(label), 1, {}, 0, 0, "test")
    seen = []
    override: dict[str, Any] = {signal: value}
    for i in range(duration * 5 + 1):
        result = scorer.update(make_fused(i, i / 5, **override), prediction)
        if result.is_event:
            seen.append(result.level)
    assert flag in result.flags
    assert result.level == level
    assert bool(seen) == profile.alerts_enabled


def test_calls_and_security_gaze_are_normal() -> None:
    from backend.core.types import ActivityPrediction

    profiles = load_builtin_profiles(Settings().rules_dir)
    for name in ("security_strict", "call_center"):
        scorer = HybridAnomalyScorer(profiles[name])
        prediction = ActivityPrediction(ActivityLabel.TALKING, 1, {}, 0, 0, "test")
        for ts in (0, 10, 60, 125):
            result = scorer.update(
                make_fused(
                    timestamp=ts,
                    gaze_off_screen=True,
                    phone_visible=True,
                    phone_near_face=True,
                    hand_near_ear=True,
                ),
                prediction,
            )
            assert result.flags == []
            assert not result.is_event


def test_paused_frames_do_not_teach_the_baseline() -> None:
    scorer = HybridAnomalyScorer(RuleProfile(name="test", rules=[], baseline_window_s=30))
    for i in range(50):
        result = scorer.update(make_fused(i, i / 5, camera_moved=True), None)
    assert result.baseline_progress == 0.0
    assert result.deviation_score == 0.0
    for i in range(50, 60):  # learning starts with the first frame after the pause
        result = scorer.update(make_fused(i, i / 5), None)
    assert result.baseline_progress == pytest.approx(1.8 / 30, abs=0.01)
