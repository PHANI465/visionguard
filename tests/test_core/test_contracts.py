from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import numpy as np
import pytest
from pydantic import ValidationError

from backend.core.events import (
    VG_EVENT_ADAPTER,
    WEBHOOK_EVENT_TYPES,
    ActivityEvent,
    AnomalyEvent,
    OverlayEvent,
    OverlayPerson,
    PersonEvent,
    PhoneEpisodeEvent,
    StatusEvent,
)
from backend.core.features import (
    BASELINE_INDICES,
    FEATURE_DIM,
    FEATURE_INDEX,
    FEATURE_SCHEMA,
    OBJECT_SLICE,
)
from backend.core.rules import Rule, RuleProfile, Thresholds
from backend.core.testing import fused_stream, make_fused
from backend.core.types import (
    ActivityLabel,
    BBox,
    PhoneInteraction,
    PresenceState,
    SeverityLevel,
    Signals,
    TrackedPerson,
)


def test_feature_schema_layout() -> None:
    assert FEATURE_DIM == 114
    assert len(set(FEATURE_SCHEMA)) == FEATURE_DIM
    assert FEATURE_INDEX["pose_0_x"] == 0
    assert FEATURE_INDEX["pose_32_z"] == 98
    assert FEATURE_INDEX["pose_present"] == 99
    assert FEATURE_SCHEMA[OBJECT_SLICE][-1] == "extra_persons"
    assert len(BASELINE_INDICES) == 27
    assert all(0 <= i < FEATURE_DIM for i in BASELINE_INDICES)


def test_bbox_geometry() -> None:
    a, b = BBox(0, 0, 0.5, 0.5), BBox(0.25, 0.25, 0.75, 0.75)
    assert a.area == pytest.approx(0.25)
    assert a.iou(b) == pytest.approx(0.0625 / (0.25 + 0.25 - 0.0625))
    assert a.iou(BBox(0.6, 0.6, 0.7, 0.7)) == 0.0


def test_make_fused_defaults_and_overrides() -> None:
    f = make_fused(3, phone_visible=True, person_count=2, slots={"iris_dx": 0.5})
    assert f.vector.shape == (FEATURE_DIM,)
    assert f.vector.dtype == np.float32
    assert f.signals.phone_visible
    assert f.signals.person_count == 2
    assert f.vector[FEATURE_INDEX["iris_dx"]] == pytest.approx(0.5)
    assert f.vector[FEATURE_INDEX["extra_persons"]] == pytest.approx(1 / 3)
    frames = list(fused_stream(10, fps=5.0, gaze_off_screen=True))
    assert frames[-1].timestamp - frames[0].timestamp == pytest.approx(9 / 5)
    assert all(fr.signals.gaze_off_screen for fr in frames)


def test_rule_validation() -> None:
    Rule(id="phone_detected", signal="phone_visible", op="==", value=True, severity=0.8)
    Rule(id="talk", signal="activity", op="==", value="talking", severity=0.5)
    with pytest.raises(ValidationError):
        Rule(id="bad", signal="not_a_signal", op="==", value=True, severity=0.5)
    with pytest.raises(ValidationError):
        Rule(id="bad", signal="activity", op=">", value="talking", severity=0.5)
    with pytest.raises(ValidationError):
        Rule(id="Bad-Id", signal="phone_visible", op="==", value=True, severity=0.5)
    with pytest.raises(ValidationError):
        Thresholds(low=0.6, medium=0.3, high=0.8)
    r = Rule(id="dup", signal="phone_visible", op="==", value=True, severity=0.5)
    with pytest.raises(ValidationError):
        RuleProfile(name="p", rules=[r, r])


def test_every_signal_is_rule_addressable() -> None:
    for name in Signals.field_names():
        Rule(id="r_" + name[:40], signal=name, op="==", value=True, severity=0.1)


def test_event_wire_format_roundtrip() -> None:
    sid = uuid4()
    act = ActivityEvent(
        session_id=sid,
        label=ActivityLabel.PHONE_USE,
        confidence=0.9,
        changed=True,
        model="heuristic-v1",
        frame_number=10,
        feature_vector=[0.1, 0.2],
    )
    wire = act.model_dump(mode="json")
    assert wire["type"] == "activity"
    assert wire["label"] == "phone_use"
    assert "feature_vector" not in wire  # DB-only field never goes on the wire
    anom = AnomalyEvent(
        session_id=sid,
        severity=0.82,
        level=SeverityLevel.HIGH,
        flags=["phone_detected"],
        rule_score=0.8,
        deviation_score=0.1,
        frame_number=12,
        snapshot_path="x.jpg",
    )
    assert "snapshot_path" not in anom.model_dump(mode="json")
    for ev in (
        act,
        anom,
        StatusEvent(session_id=sid, state="running"),
        OverlayEvent(session_id=sid, sequence=1, width=640, height=360),
    ):
        parsed = VG_EVENT_ADAPTER.validate_json(json.dumps(ev.model_dump(mode="json")))
        assert type(parsed) is type(ev)


def test_w3_people_and_phone_episode_events() -> None:
    sid = uuid4()
    person = PersonEvent(
        session_id=sid,
        person_id=2,
        event="returned",
        state=PresenceState.PRESENT,
        seat=1,
        absent_s=12.5,
        frame_number=40,
    )
    wire = person.model_dump(mode="json")
    assert (wire["type"], wire["event"], wire["state"], wire["is_primary"]) == (
        "person",
        "returned",
        "present",
        False,
    )
    started = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
    episode = PhoneEpisodeEvent(
        session_id=sid,
        person_id=2,
        event="ended",
        started_at=started,
        ended_at=started + timedelta(seconds=9),
        duration_s=9.0,
        interaction=PhoneInteraction.TEXTING,
        interaction_seconds={PhoneInteraction.TEXTING: 7.0, PhoneInteraction.HOLDING: 2.0},
        frame_number=90,
    )
    ep_wire = episode.model_dump(mode="json")
    assert ep_wire["interaction_seconds"] == {"texting": 7.0, "holding": 2.0}
    overlay = OverlayEvent(
        session_id=sid,
        sequence=3,
        width=640,
        height=360,
        persons=[
            OverlayPerson(
                keypoints=[],
                bbox=(0.1, 0.1, 0.4, 0.9),
                person_id=2,
                seat=1,
                state=PresenceState.AWAY,
                phone=PhoneInteraction.CALLING,
            )
        ],
    )
    for ev in (person, episode, overlay):
        parsed = VG_EVENT_ADAPTER.validate_json(json.dumps(ev.model_dump(mode="json")))
        assert parsed == ev
    with pytest.raises(ValidationError):
        PersonEvent(session_id=sid, person_id=0, event="appeared", state="present", frame_number=1)
    with pytest.raises(ValidationError):
        PersonEvent(session_id=sid, person_id=1, event="vanished", state="present", frame_number=1)
    assert {"person", "phone_episode"} <= set(WEBHOOK_EVENT_TYPES)
    assert "overlay" not in WEBHOOK_EVENT_TYPES


def test_w3_tracked_person_defaults() -> None:
    person = TrackedPerson(person_id=1, bbox=BBox(0, 0, 1, 1), state=PresenceState.PRESENT)
    assert (person.track_id, person.seat, person.is_primary, person.phone) == (None, None, False, None)
    fused = make_fused()
    assert fused.people == []
    assert (fused.signals.subject_mismatch, fused.signals.phone_interaction) == (False, "none")
