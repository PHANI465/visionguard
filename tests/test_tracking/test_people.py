from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from backend.core.testing import make_frame
from backend.core.types import BBox, FloatArray, Frame, ImageArray, PresenceState
from backend.tracking.appearance import AppearanceWorker, HistogramEmbedder, body_crop
from backend.tracking.association import Observation
from backend.tracking.people import PeopleTracker, TrackingThresholds

LEFT = BBox(0.05, 0.1, 0.35, 0.95)
RIGHT = BBox(0.60, 0.1, 0.90, 0.95)
SHIFT = BBox(0.17, 0.1, 0.47, 0.95)
A = np.array([1, 0], dtype=np.float32)
B = np.array([0, 1], dtype=np.float32)


def frame(ts: float) -> Frame:
    return make_frame(sequence=int(ts * 100), timestamp=ts, width=64, height=48)


def thresholds(**overrides: float) -> TrackingThresholds:
    return replace(TrackingThresholds(), **overrides)


def test_relink_after_occlusion_and_confirmed_absence() -> None:
    tracker = PeopleTracker(2)
    original = Observation(LEFT, 4, standing=True)
    assert not tracker.update(frame(0), [original], {4: A})
    assert tracker.update(frame(2), [original], {4: A})[0].person_id == 1
    assert tracker.events[0].state == PresenceState.AWAY
    assert tracker.update(frame(2.5), [], {}) == []
    assert tracker.events == []
    assert tracker.update(frame(2.55), [original], {})[0].person_id == 1
    tracker.update(frame(3.2), [], {})
    assert [(e.event, e.state) for e in tracker.events] == [("left", PresenceState.ABSENT)]
    shifted = Observation(BBox(0.09, 0.1, 0.39, 0.95), 10)
    linked = tracker.update(frame(5.1), [shifted], {10: A * 2})
    assert [p.person_id for p in linked] == [1]
    (event,) = tracker.events
    assert event.event == "returned"
    assert event.absent_s == pytest.approx(1.9)
    assert event.state == PresenceState.AWAY
    tracker.update(frame(6), [])
    stranger = Observation(LEFT, 11)
    assert not tracker.update(frame(8), [stranger], {11: B})
    assert not tracker.update(frame(8.5), [stranger], {11: B})
    wrong = tracker.update(frame(9.5), [stranger], {11: B})
    assert [p.person_id for p in wrong] == [2]
    assert tracker.events[0].event == "appeared"
    tracker.close()
    assert not tracker._records
    assert not tracker.events


def test_covisible_identities_stay_distinct_and_limit_is_respected() -> None:
    tracker = PeopleTracker(2)
    other = Observation(SHIFT, 6, standing=True)
    first = Observation(LEFT, 5, standing=True)
    observations = [first, other, Observation(RIGHT, 7)]
    assert not tracker.update(frame(1), observations, {5: A, 6: A, 7: A})
    assert not tracker.events
    faces = tracker.update(frame(3), observations, {5: A, 6: A, 7: A})
    assert [p.person_id for p in faces] == [1, 2]
    faces = tracker.update(frame(4), [other, first], {5: A, 6: A})
    assert {p.track_id: p.person_id for p in faces} == {5: 1, 6: 2}
    assert tracker.events == []
    with pytest.raises(ValueError, match="nondecreasing"):
        tracker.update(frame(1), [first])


def test_missing_raw_ids_keep_identity_using_iou_until_tracker_acquires() -> None:
    tracker = PeopleTracker(2)
    assert not tracker.update(frame(0), [Observation(LEFT, None)])
    assert not tracker.update(frame(0.2), [Observation(LEFT, None)])
    assert not tracker.update(frame(0.4), [Observation(LEFT, 6)])
    assert not tracker.events
    (person,) = tracker.update(frame(1.4), [Observation(LEFT, 6)])
    assert (person.person_id, person.seat) == (1, 1)
    assert tracker.update(frame(1.6), [Observation(LEFT, None)])[0].person_id == 1


def test_short_sightings_do_not_emit_events_or_spend_an_identity() -> None:
    tracker = PeopleTracker(1)
    ghost = Observation(LEFT, 1, standing=True)
    for ts, visible in [(0, [ghost]), (0.4, [ghost]), (1, []), (1.4, [ghost]), (2.2, [ghost]), (3, [])]:
        assert not tracker.update(frame(ts), visible)
        assert not tracker.events
    visitor = Observation(RIGHT, 2, standing=True)
    assert not tracker.update(frame(4), [visitor])
    assert not tracker.update(frame(5), [replace(visitor, bbox=LEFT)])
    (person,) = tracker.update(frame(6), [visitor])
    assert (person.person_id, person.seat, person.state) == (1, None, PresenceState.AWAY)
    assert [event.event for event in tracker.events] == ["appeared"]
    tracker.update(frame(7), [])
    assert [event.event for event in tracker.events] == ["left"]


def test_sustained_duplicate_can_continue_the_identity_once_its_old_box_disappears() -> None:
    tracker = PeopleTracker(2)
    original = Observation(LEFT, 1)
    duplicate = Observation(BBox(0.08, 0.10, 0.38, 0.95), 2)
    tracker.update(frame(0), [original])
    tracker.update(frame(1.4), [original])
    for ts in (1.6, 2, 3, 3.6):
        assert [person.person_id for person in tracker.update(frame(ts), [original, duplicate])] == [1]
        assert not tracker.events
    (person,) = tracker.update(frame(3.8), [duplicate])
    assert (person.track_id, person.person_id) == (2, 1)
    assert not tracker.events


def test_seat_swap_and_visible_presence_hysteresis() -> None:
    tracker = PeopleTracker(2, thresholds(seat_settle_s=1.0, presence_confirm_s=0.3))
    originals = [Observation(LEFT, 1), Observation(RIGHT, 2)]
    tracker.update(frame(0), originals)
    settled = tracker.update(frame(1), originals)
    assert [(person.seat, person.state) for person in settled] == [
        (1, PresenceState.PRESENT),
        (2, PresenceState.PRESENT),
    ]
    assert [(e.event, e.state) for e in tracker.events if e.person_id == 1] == [
        ("appeared", PresenceState.AWAY),
        ("state_changed", PresenceState.PRESENT),
        ("seat_changed", PresenceState.PRESENT),
    ]
    tracker.update(frame(1.2), [Observation(SHIFT, 1), originals[1]])
    assert not tracker.events
    tracker.update(frame(1.4), originals)
    assert not tracker.events
    swapped = [Observation(RIGHT, 1), Observation(LEFT, 2)]
    tracker.update(frame(1.5), swapped)
    assert not tracker.events
    tracker.update(frame(2), swapped)
    assert [(e.event, e.state) for e in tracker.events] == [("state_changed", PresenceState.AWAY)] * 2
    moved = tracker.update(frame(2.6), swapped)
    assert [p.seat for p in moved] == [2, 1]
    assert [(e.person_id, e.previous_seat, e.seat) for e in tracker.events if e.event == "seat_changed"] == [
        (1, 1, 2),
        (2, 2, 1),
    ]
    assert [p.person_id for p in moved if p.is_primary] == [1]
    assert not tracker.mismatch


def _left_subject(tracker: PeopleTracker) -> None:
    subject = Observation(LEFT, 1)
    tracker.update(frame(0), [subject], {1: A})
    tracker.update(frame(1), [subject], {1: A})
    tracker.update(frame(2), [], {})
    assert tracker.events[0].event == "left"


def test_seat_first_relinks_an_ambiguous_return_as_the_subject() -> None:
    # W4: after standing and walking, the live subject scored below 0.60 on return. In the
    # subject's own seat, anything short of clearly different is the subject again.
    tracker = PeopleTracker(2, thresholds(seat_settle_s=1.0, subject_confirm_s=1.0))
    _left_subject(tracker)
    partial = Observation(BBox(0.13, 0.20, 0.22, 0.50), 2)
    for time in (4.0, 4.4, 4.8, 5.1):
        assert not tracker.update(frame(time), [partial], {2: B})
        assert not tracker.mismatch
    settled = Observation(LEFT, 3)
    ambiguous = np.array([0.75, 0.66], dtype=np.float32)
    returned = []
    for time in (5.2, 5.6, 6.0, 6.4, 6.8):
        people = tracker.update(frame(time), [settled], {3: ambiguous})
        returned.extend(event for event in tracker.events if event.event == "returned")
        assert not tracker.mismatch
        assert all(person.person_id == 1 for person in people)
    assert [event.person_id for event in returned] == [1]
    assert [person.is_primary for person in people] == [True]


def test_clearly_different_occupant_raises_mismatch_until_the_subject_returns() -> None:
    tracker = PeopleTracker(2, thresholds(seat_settle_s=1.0, subject_confirm_s=1.0))
    _left_subject(tracker)
    settled = Observation(LEFT, 3)
    visitor = None
    for step in range(30):
        people = tracker.update(frame(5 + step / 5), [settled], {3: B})
        assert all(person.person_id != 1 for person in people)
        if people and tracker.mismatch:
            (visitor,) = people
            break
    assert visitor is not None
    assert visitor.person_id == 2
    assert visitor.is_primary
    assert tracker.events[-1].event == "subject_mismatch"
    assert tracker.events[-1].state == PresenceState.PRESENT

    later = 5 + step / 5 + 0.3
    tracker.update(frame(later), [Observation(BBox(0.12, 0.1, 0.42, 0.95), 4), settled], {4: A, 3: B})
    assert tracker.primary_id == 1
    assert not tracker.mismatch
    assert tracker.events[0].event == "returned"


def test_new_bytetrack_id_bridges_recent_motion_with_no_embedding() -> None:
    tracker = PeopleTracker(2)
    originals = [Observation(LEFT, 1), Observation(RIGHT, 2)]
    tracker.update(frame(0), originals)
    tracker.update(frame(1.4), originals)
    tracker.update(frame(2.1), [originals[1]])
    assert tracker.events[0].event == "left"
    people = tracker.update(frame(2.5), [Observation(SHIFT, 3), originals[1]])
    assert {item.track_id: item.person_id for item in people} == {3: 1, 2: 2}
    assert [event.event for event in tracker.events] == ["returned"]


def test_background_appearance_job_is_bounded_and_crops_exclude_head() -> None:
    ran, release = Event(), Event()

    class Embedder:
        def embed(self, crop: ImageArray) -> FloatArray:
            assert crop.shape[0] < source.height
            ran.set()
            assert release.wait(4)
            return A

    source = frame(0)
    source.image[:10] = 255
    crop = body_crop(source, LEFT)
    assert crop.size > 0
    assert not crop.any()
    assert np.linalg.norm(HistogramEmbedder().embed(crop)) == pytest.approx(1)
    worker = AppearanceWorker(Embedder())
    try:
        assert worker.submit(source, {17: LEFT, 18: BBox(0, 0, 0, 0)})
        assert ran.wait(4)
        assert not worker.submit(source, {19: RIGHT})
        assert worker.poll() == {}
        release.set()
        assert worker._pending is not None
        worker._pending.result(timeout=4)
        assert list(worker.poll()) == [17]
        assert worker.poll() == {}
        assert not worker.submit(source, {})
    finally:
        release.set()
        worker.close()
    assert worker._pending is None


def test_tracker_waits_for_background_reidentification() -> None:
    class Worker(AppearanceWorker):
        def __init__(self) -> None:
            self.vectors: dict[int, FloatArray] = {}
            self.submitted: list[int] = []
            self.closed = False

        def poll(self) -> dict[int, FloatArray]:
            return self.vectors

        def submit(self, frame: Frame, boxes: dict[int, BBox]) -> bool:
            self.submitted.extend(boxes)
            return bool(boxes)

        def close(self) -> None:
            self.vectors.clear()
            self.closed = True

    worker = Worker()
    tracker = PeopleTracker(2, worker=worker)
    original = Observation(LEFT, 1)
    tracker.update(frame(0), [original])
    worker.vectors = {1: A}
    tracker.update(frame(0.2), [original])
    tracker.update(frame(1.4), [original])
    worker.vectors = {}
    tracker.update(frame(2.1), [])
    new = Observation(LEFT, 2)
    assert not tracker.update(frame(4), [new])
    assert worker.submitted == [1, 1, 1, 2]
    worker.vectors = {2: A}
    assert tracker.update(frame(4.2), [new])[0].person_id == 1
    assert tracker.events[0].event == "returned"
    tracker.close()
    assert worker.closed
    assert not tracker._records


def test_pose_and_face_association_respects_cap_and_rejects_standing_seat() -> None:
    from backend.core.types import ObjectClass, ObjectDetection, PersonPose
    from backend.core.types import PoseLandmark as L
    from backend.tracking.association import observations

    objects = [
        ObjectDetection(ObjectClass.PERSON, "person", 0.99, RIGHT, 1),
        ObjectDetection(ObjectClass.PERSON, "person", 0.80, LEFT, 2),
    ]
    points = np.zeros((33, 4), dtype=np.float32)
    for hip, knee, ankle in (
        (L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE),
        (L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE),
    ):
        points[[hip, knee, ankle]] = [(0.2, 0.45, 0, 1), (0.2, 0.7, 0, 1), (0.2, 0.92, 0, 1)]
    pose = PersonPose(points, LEFT, 1)
    faces = [BBox(0.7, 0.2, 0.8, 0.3), BBox(0.15, 0.15, 0.25, 0.25)]
    seen = observations(objects, [pose], faces, 1, preferred_track_id=2)
    (only,) = seen
    assert (only.track_id, only.pose_index, only.face_index, only.standing) == (2, 0, 1, True)
    tracker = PeopleTracker(1)
    tracker.update(frame(0), seen)
    standing = tracker.update(frame(2), seen)[0]
    assert standing.seat is None
    assert standing.state == PresenceState.AWAY
    stationary = [replace(only, standing=False)]
    tracker.update(frame(2.2), stationary)
    seating = tracker.update(frame(4), stationary)[0]
    assert seating.seat == 1
    assert seating.state == PresenceState.PRESENT
    tracker.update(frame(4.2), seen)
    tracker.update(frame(4.8), seen)
    assert [(e.event, e.state) for e in tracker.events] == [("state_changed", PresenceState.AWAY)]


def test_deeper_or_raised_narrow_subject_is_away_without_a_second_seat() -> None:
    tracker = PeopleTracker(1, thresholds(seat_settle_s=1.0))
    seated = BBox(0.1, 0.3, 0.65, 1)
    for ts in (0, 1):
        tracker.update(frame(ts), [Observation(seated, 1)])
    deeper = BBox(0.23, 0.46, 0.53, 0.84)
    tracker.update(frame(1.2), [Observation(deeper, 1)])
    (person,) = tracker.update(frame(1.7), [Observation(deeper, 1)])
    assert person.state == PresenceState.AWAY
    assert person.seat == 1
    raised = BBox(0.23, 0.01, 0.53, 0.92)
    tracker.update(frame(2), [Observation(raised, 1)])
    (person,) = tracker.update(frame(3.2), [Observation(raised, 1)])
    assert person.state == PresenceState.AWAY
    assert person.seat == 1
    tracker.update(frame(3.4), [Observation(seated, 1)])
    (person,) = tracker.update(frame(3.9), [Observation(seated, 1)])
    assert person.state == PresenceState.PRESENT
    assert [(event.event, event.state) for event in tracker.events] == [
        ("state_changed", PresenceState.PRESENT)
    ]


def test_leaning_visitor_cannot_create_overlapping_seat_but_uses_separate_chair() -> None:
    tracker = PeopleTracker(2, thresholds(seat_settle_s=1.0))
    primary = Observation(BBox(0.1, 0.2, 0.5, 0.95), 1)
    leaning = Observation(BBox(0.33, 0.15, 0.63, 0.9), 2)
    tracker.update(frame(0), [primary, leaning])
    people = tracker.update(frame(1.2), [primary, leaning])
    assert [(p.seat, p.state) for p in people] == [(1, PresenceState.PRESENT)]
    people = tracker.update(frame(2), [primary, leaning])
    assert [(p.seat, p.state) for p in people] == [(1, PresenceState.PRESENT), (None, PresenceState.AWAY)]
    separate = Observation(BBox(0.7, 0.25, 0.9, 0.8), 2)
    tracker.update(frame(2.2), [primary, separate])
    people = tracker.update(frame(3.3), [primary, separate])
    assert [(p.seat, p.state) for p in people] == [(1, PresenceState.PRESENT), (2, PresenceState.PRESENT)]


def test_seat_reference_adapts_to_sustained_in_zone_geometry() -> None:
    tracker = PeopleTracker(1, thresholds(seat_settle_s=1.0))
    seated = BBox(0.1, 0.15, 0.55, 0.95)
    adjusted = BBox(0.1, 0.25, 0.45, 0.9)
    for ts in (0, 1):
        tracker.update(frame(ts), [Observation(seated, 1)])
    tracker.update(frame(1.2), [Observation(adjusted, 1)])
    assert tracker._seats[1] == seated
    for ts in (2.3, 3.3):
        tracker.update(frame(ts), [Observation(adjusted, 1)])
    assert tracker._seats[1] == adjusted
    assert not tracker.events
