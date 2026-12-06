import numpy as np
import pytest

from backend.core.testing import make_frame
from backend.core.types import BBox, ObjectClass, ObjectDetection, PersonPose, PresenceState, TrackedPerson
from backend.core.types import PhoneInteraction as Kind
from backend.core.types import PoseLandmark as L
from backend.tracking.phone import (
    PhoneEpisodes,
    PhoneThresholds,
    Speakerphone,
    handheld_owners,
    interaction,
)


def test_episode_bridges_short_gap_and_dominant_time() -> None:
    episodes = PhoneEpisodes(PhoneThresholds(min_start_s=1, max_gap_s=1))

    def step(time: float, kind: Kind | None):
        return episodes.update(make_frame(int(time * 10), time, 8, 8), {1: kind} if kind else {})

    assert step(0, Kind.TEXTING) == []
    assert step(0.5, Kind.TEXTING) == []
    (started,) = step(1, Kind.TEXTING)
    assert started.event == "started"
    assert started.duration_s == 1
    assert started.timestamp.timestamp() == 1
    assert step(1.4, None) == []
    assert step(1.8, Kind.CALLING) == []
    assert step(2.4, Kind.CALLING) == []
    (ended,) = step(3.5, None)
    assert ended.event == "ended"
    assert ended.episode_id == started.episode_id
    assert ended.started_at.timestamp() == 0
    assert ended.ended_at is not None
    assert ended.ended_at.timestamp() == 2.4
    assert ended.duration_s == 2.4
    assert ended.interaction == Kind.TEXTING
    assert ended.interaction_seconds == pytest.approx({Kind.TEXTING: 1.8, Kind.CALLING: 0.6})
    assert step(3.8, Kind.HOLDING) == []
    assert step(5, None) == []
    assert episodes.finish(None) == []


def test_session_end_flushes_only_open_episodes() -> None:
    episodes = PhoneEpisodes(PhoneThresholds(min_start_s=1))
    episodes.update(make_frame(timestamp=0), {1: Kind.HOLDING})
    episodes.update(make_frame(timestamp=0.5), {1: Kind.HOLDING})
    started = episodes.update(make_frame(timestamp=1), {1: Kind.CALLING, 2: Kind.HOLDING})
    (ended,) = episodes.finish(make_frame(sequence=8, timestamp=1.5))
    assert ended.episode_id == started[0].episode_id
    assert ended.ended_at is not None
    assert ended.ended_at.timestamp() == 1.5
    assert ended.duration_s == 1.5
    assert ended.frame_number == 8
    assert episodes.finish(make_frame(timestamp=2)) == []


def test_phone_type_geometry_and_box_only() -> None:
    body = BBox(0.1, 0.05, 0.65, 0.95)
    face = BBox(0.3, 0.12, 0.45, 0.30)
    points = np.zeros((33, 4), dtype=np.float32)
    points[L.LEFT_EAR] = (0.30, 0.20, 0, 1)
    points[L.RIGHT_EAR] = (0.45, 0.20, 0, 1)
    points[L.LEFT_WRIST] = (0.39, 0.54, 0, 1)
    pose = PersonPose(points, body, 1)
    person = TrackedPerson(1, body, PresenceState.PRESENT, pose_index=0)
    low, ear, raised = (
        BBox(0.35, 0.49, 0.43, 0.56),
        BBox(0.27, 0.17, 0.32, 0.24),
        BBox(0.40, 0.31, 0.48, 0.36),
    )
    assert interaction(person, low, pose, face, 0, -20) == Kind.TEXTING
    assert interaction(person, low, pose, face, 0, 0) == Kind.HOLDING
    assert interaction(person, ear, pose, face, 0, 0) == Kind.CALLING
    assert interaction(person, raised, pose, face, 17, 0) == Kind.BROWSING
    assert interaction(person, raised, pose, face, -17, 0) == Kind.HOLDING
    assert interaction(person, None, pose, face, 0, -20) == Kind.TEXTING
    points[L.LEFT_WRIST] = (0.30, 0.20, 0, 1)
    assert interaction(person, None, pose, face, None, None) == Kind.CALLING
    # Without a pose there is no ear evidence: a phone high in the box is not a call.
    assert interaction(person, ear, None, face, None, None) == Kind.HOLDING
    assert interaction(person, low, None, face, 0, -20) == Kind.HOLDING


def test_phone_shown_to_the_camera_is_not_a_call() -> None:
    body = BBox(0.1, 0.05, 0.65, 0.95)
    face = BBox(0.3, 0.12, 0.45, 0.30)
    points = np.zeros((33, 4), dtype=np.float32)
    points[L.LEFT_EAR] = (0.30, 0.20, 0, 1)
    points[L.RIGHT_EAR] = (0.45, 0.20, 0, 1)
    pose = PersonPose(points, body, 1)
    person = TrackedPerson(1, body, PresenceState.PRESENT, pose_index=0)
    in_front = BBox(0.33, 0.14, 0.42, 0.28)  # covers the face centre
    large_beside = BBox(0.15, 0.10, 0.31, 0.32)  # beside the face but bigger than a phone at the ear
    central = BBox(0.34, 0.22, 0.40, 0.29)  # near an ear but centred on the face, not beside it
    for box in (in_front, large_beside, central):
        assert interaction(person, box, pose, face, 0, 0) == Kind.HOLDING
    # The same geometry with no ear landmark visible is not a call either.
    points[[L.LEFT_EAR, L.RIGHT_EAR], 3] = 0
    assert interaction(person, BBox(0.27, 0.17, 0.32, 0.24), pose, face, 0, 0) == Kind.HOLDING


def test_speakerphone_needs_held_phone_and_sustained_talking() -> None:
    speaker = Speakerphone(PhoneThresholds(talk_window_s=1.0, talk_hold_s=2.0))
    talking = [0.2, 0.6] * 20
    times = [i / 5 for i in range(len(talking))]
    # Talking without a phone is never a call.
    assert not any(speaker.update(ts, 1, mar, False) for ts, mar in zip(times, talking, strict=True))
    results = [speaker.update(ts + 10, 1, mar, True) for ts, mar in zip(times, talking, strict=True)]
    first = results.index(True)
    assert times[first] >= 2.0
    assert all(results[first:])
    # A still mouth ends it; a different primary person starts from scratch.
    assert not any(speaker.update(20 + i / 5, 1, 0.2, True) for i in range(10))
    speaker.update(30, 1, 0.6, True)
    assert not speaker.update(30.2, 2, 0.2, True)
    assert not speaker.update(30.4, 2, 0.6, True)
    assert not speaker.update(31, 2, None, True)


def test_phone_in_overlapping_people_goes_to_single_hand_owner() -> None:
    a = TrackedPerson(1, BBox(0.1, 0.1, 0.65, 0.9), PresenceState.PRESENT, pose_index=0)
    b = TrackedPerson(2, BBox(0.45, 0.1, 0.9, 0.9), PresenceState.PRESENT, pose_index=1)
    points_a = np.zeros((33, 4), dtype=np.float32)
    points_b = points_a.copy()
    points_b[L.RIGHT_WRIST] = (0.51, 0.5, 0, 1)
    poses = [PersonPose(points_a, a.bbox, 1), PersonPose(points_b, b.bbox, 1)]
    phone = ObjectDetection(ObjectClass.PHONE, "cell phone", 0.8, BBox(0.48, 0.45, 0.53, 0.56))
    weak = ObjectDetection(ObjectClass.PHONE, "cell phone", 0.1, a.bbox)
    outside = ObjectDetection(ObjectClass.PHONE, "cell phone", 0.9, BBox(0, 0, 0.05, 0.1))
    assert handheld_owners([a, b], [phone, weak, outside], 0.35, poses=poses) == {0: 2}


def test_established_phone_episode_bridges_a_long_dropout_but_spikes_cannot_open_one() -> None:
    episodes = PhoneEpisodes()

    def step(ts: float, phone_seen: bool):
        evidence = {1: Kind.HOLDING} if phone_seen else {}
        return episodes.update(make_frame(timestamp=ts, width=8, height=8), evidence)

    assert not step(0, True)
    assert not step(2, True)
    for index in range(1, 8):
        assert not step(2 + index / 5, True)
    (start,) = step(3.61, True)
    assert start.event == "started"
    assert start.started_at.timestamp() == 2
    assert not step(5, False)
    assert not step(6.2, True)
    (end,) = step(9.2, False)
    assert end.episode_id == start.episode_id
    assert end.ended_at is not None
    assert end.ended_at.timestamp() == pytest.approx(6.2)
