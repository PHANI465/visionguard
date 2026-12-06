"""Session identities, seats and presence. All state transitions use frame timestamps."""

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import hypot
from statistics import median
from uuid import uuid4

import numpy as np
import structlog

from backend.core.events import PersonEvent, PersonEventKind, ts_to_dt
from backend.core.types import BBox, FloatArray, Frame, PresenceState, TrackedPerson
from backend.tracking.appearance import AppearanceWorker, unit
from backend.tracking.association import Observation, fraction_inside, match_boxes

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class TrackingThresholds:
    left_after_s: float = 0.6
    # ByteTrack's ten-update buffer at the target 5 FPS.
    fragment_s: float = 2.0
    # Ten consecutive observations at 5 FPS span nine 0.2 s intervals.
    identity_confirm_s: float = 1.8
    # Allow a short motion step only with substantial overlap or close centers at comparable scale.
    fragment_iou: float = 0.25
    fragment_center: float = 0.12
    # Leave a wide abstention band for clothing similarity across pose and lighting changes.
    reid_similarity: float = 0.92
    settled_similarity: float = 0.82
    different_similarity: float = 0.60
    # Seat-first identity (W4 decision): someone settling into the enrolled subject's seat while
    # the subject is absent is the subject again, unless appearance is clearly different. Live
    # test bc074b7f scored the returning subject below 0.60 after standing and walking, so the
    # seat uses a stricter bar. Unmeasured on real swaps: no swap clip exists yet.
    seat_different_similarity: float = 0.40
    # A returning subject can enter away from their seat, but relinks still need position support.
    reid_radius: float = 0.45
    position_penalty: float = 0.10
    # Relative to the stored crop, reject likely partial crops and close-match only seated geometry.
    comparable_scale: float = 0.65
    immediate_iou: float = 0.50
    untracked_iou: float = 0.35
    # Sample settled candidates on successive frames. Established people refresh less often.
    pending_sample_s: float = 0.18
    min_distinct_samples: int = 3
    refresh_s: float = 2.0
    gallery_size: int = 4
    seat_settle_s: float = 1.4
    seat_stability: float = 0.08
    seat_min_radius: float = 0.07
    seat_width_fraction: float = 0.40
    seat_height_fraction: float = 0.32
    seat_exit_margin: float = 1.25
    # At this scale a short box is a partial or deeper view, even if its center still overlaps the seat.
    seat_min_height_ratio: float = 0.65
    # Raising the center by roughly a fifth of the seated height and narrowing the body indicates standing.
    seat_raised_center_fraction: float = 0.18
    seat_raised_aspect_ratio: float = 0.75
    # Footprints sharing at least a third of the smaller zone belong to the same seating area.
    seat_zone_overlap: float = 1 / 3
    # Update a seat only after a sustained stable in-zone pose, so initial leaning does not pin its center.
    seat_adapt_s: float = 2.0
    presence_confirm_s: float = 0.4
    subject_confirm_s: float = 1.4
    seat_samples: int = 24


@dataclass(slots=True)
class _SeatDwell:
    samples: deque[BBox]
    anchor: BBox | None = None
    since: float = 0.0
    inside: bool = False

    def reset(self) -> None:
        self.samples.clear()
        self.anchor = None


@dataclass(slots=True)
class _Person:
    person_id: int
    key: int
    bbox: BBox
    last_seen: float
    dwell: _SeatDwell
    state: PresenceState = PresenceState.AWAY
    seat: int | None = None
    standing: bool = False
    absent_at: float | None = None
    pending_state: PresenceState | None = None
    pending_at: float = 0.0
    gallery: deque[FloatArray] = field(default_factory=deque, repr=False)
    different_from: set[int] = field(default_factory=set)


@dataclass(slots=True, repr=False)
class _Sample:
    box: BBox
    at: float
    vector: FloatArray


@dataclass(slots=True, repr=False)
class _Pending:
    anchor: BBox
    box: BBox
    since: float
    visible_since: float
    last_seen: float
    samples: deque[_Sample]
    dwell: _SeatDwell
    covisible: set[int] = field(default_factory=set)


def distance(first: BBox, second: BBox) -> float:
    x, y = first.center
    xx, yy = second.center
    return hypot(x - xx, y - yy)


def median_box(boxes: Sequence[BBox]) -> BBox:
    return BBox(
        median(box.x1 for box in boxes),
        median(box.y1 for box in boxes),
        median(box.x2 for box in boxes),
        median(box.y2 for box in boxes),
    )


class PeopleTracker:
    def __init__(
        self,
        limit: int,
        thresholds: TrackingThresholds = TrackingThresholds(),
        worker: AppearanceWorker | None = None,
    ) -> None:
        self.session_id = uuid4()
        self.thresholds = thresholds
        self.limit = limit
        self.worker = worker
        self.events: list[PersonEvent] = []
        self.enrolled: int | None = None
        self.primary_id: int | None = None
        self.mismatch = False
        self._primary_seat: int | None = None
        self._occupant: tuple[int, float] | None = None
        self._records: dict[int, _Person] = {}
        self._seats: dict[int, BBox] = {}
        self._pending: dict[int, _Pending] = {}
        self._submitted: dict[int, tuple[BBox, float]] = {}
        self._cached_job: dict[int, FloatArray] = {}
        self._untracked: dict[int, BBox] = {}
        self._sampled: dict[int, float] = {}
        self._next_id = 1
        self._next_key = -1
        self._last_ts: float | None = None

    def _keys(self, observations: Sequence[Observation]) -> dict[int, Observation]:
        known = {item.track_id: item for item in observations if item.track_id is not None}
        unknown = [item for item in observations if item.track_id is None]
        old = list(self._untracked)
        matches = match_boxes(
            [item.bbox for item in unknown], list(self._untracked.values()), self.thresholds.untracked_iou
        )
        self._untracked = {}
        for index, item in enumerate(unknown):
            if index in matches:
                key = old[matches[index]]
            else:
                key = self._next_key
                self._next_key -= 1
            known[key] = item
            self._untracked[key] = item.bbox
        return known

    def _event(
        self,
        frame: Frame,
        person: _Person,
        kind: PersonEventKind,
        *,
        previous_seat: int | None = None,
        absent_s: float | None = None,
    ) -> None:
        self.events.append(
            PersonEvent(
                session_id=self.session_id,
                timestamp=ts_to_dt(frame.timestamp),
                frame_number=frame.sequence,
                person_id=person.person_id,
                event=kind,
                state=person.state,
                seat=person.seat,
                previous_seat=previous_seat,
                absent_s=absent_s,
                is_primary=person.person_id == self.primary_id,
            )
        )

    def _seat_distance(self, box: BBox, seat: BBox) -> float:
        t = self.thresholds
        x, y = box.center
        sx, sy = seat.center
        return hypot(
            (x - sx) / max(t.seat_min_radius, t.seat_width_fraction * seat.width),
            (y - sy) / max(t.seat_min_radius, t.seat_height_fraction * seat.height),
        )

    def _seat_scale(self, box: BBox, seat: BBox) -> bool:
        t = self.thresholds
        raised = seat.center[1] - box.center[1] >= t.seat_raised_center_fraction * seat.height
        broad_enough = box.width * seat.height >= t.seat_raised_aspect_ratio * box.height * seat.width
        return box.height >= t.seat_min_height_ratio * seat.height and (not raised or broad_enough)

    def _in_seat(self, box: BBox, seat: BBox, limit: float = 1.0) -> bool:
        return self._seat_distance(box, seat) <= limit and self._seat_scale(box, seat)

    def _overlapping_seat(self, box: BBox, except_seat: int | None = None) -> bool:
        return any(
            max(fraction_inside(box, seat), fraction_inside(seat, box)) >= self.thresholds.seat_zone_overlap
            for seat_id, seat in self._seats.items()
            if seat_id != except_seat
        )

    def _presence(self, frame: Frame, person: _Person, state: PresenceState) -> None:
        if person.state != state:
            person.state = state
            self._event(frame, person, "state_changed")
        person.pending_state = None

    def _seating(self, frame: Frame, person: _Person, claimed: dict[int, int]) -> None:
        ts, box, t = frame.timestamp, person.bbox, self.thresholds
        seat = self._seats.get(person.seat) if person.seat is not None else None
        limit = t.seat_exit_margin if person.state == PresenceState.PRESENT else 1.0
        inside = not person.standing and seat is not None and self._in_seat(box, seat, limit)
        desired = PresenceState.PRESENT if inside else PresenceState.AWAY
        if desired == person.state:
            person.pending_state = None
        elif person.pending_state != desired:
            person.pending_state, person.pending_at = desired, ts
        elif ts - person.pending_at >= t.presence_confirm_s:
            self._presence(frame, person, desired)
        blocked = person.standing or (seat is not None and not self._seat_scale(box, seat))
        settled = self._settled_box(person.dwell, box, ts, inside=inside, blocked=blocked)
        if settled is None:
            return
        if inside and person.seat is not None:
            if not self._overlapping_seat(settled, except_seat=person.seat):
                self._seats[person.seat] = settled
            return
        nearest = self._available_seat(settled, claimed, person.person_id)
        if nearest is not None:
            self._assign_seat(frame, person, claimed, nearest, settled)

    def _settled_box(
        self, dwell: _SeatDwell, box: BBox, ts: float, *, inside: bool = False, blocked: bool
    ) -> BBox | None:
        t = self.thresholds
        if blocked:
            dwell.reset()
            return None
        if (
            dwell.anchor is None
            or distance(box, dwell.anchor) > t.seat_stability
            or not self._seat_scale(box, dwell.anchor)
            or inside != dwell.inside
        ):
            dwell.reset()
            dwell.anchor, dwell.since, dwell.inside = box, ts, inside
        dwell.samples.append(box)
        duration = t.seat_adapt_s if inside else t.seat_settle_s
        return median_box(list(dwell.samples)) if ts - dwell.since >= duration else None

    def _available_seat(self, settled: BBox, claimed: Mapping[int, int], person_id: int) -> int | None:
        candidates = [seat_id for seat_id, zone in self._seats.items() if self._in_seat(settled, zone)]
        nearest = min(candidates, key=lambda i: self._seat_distance(settled, self._seats[i]), default=None)
        if nearest is None:
            return None if self._overlapping_seat(settled) else len(self._seats) + 1
        return nearest if claimed.get(nearest, person_id) == person_id else None

    def _assign_seat(
        self, frame: Frame, person: _Person, claimed: dict[int, int], seat: int, box: BBox
    ) -> None:
        old = person.seat
        self._seats.setdefault(seat, box)
        person.seat = seat
        claimed[seat] = person.person_id
        if self.enrolled is None:
            self.enrolled, self.primary_id, self._primary_seat = person.person_id, person.person_id, seat
        self._presence(frame, person, PresenceState.PRESENT)
        if old != seat:
            self._event(frame, person, "seat_changed", previous_seat=old)

    def _comparable(self, box: BBox, reference: BBox) -> bool:
        t = self.thresholds
        return min(box.width, reference.width) >= t.comparable_scale * max(
            box.width, reference.width
        ) and min(box.height, reference.height) >= t.comparable_scale * max(box.height, reference.height)

    def _fragment(self, box: BBox, previous: BBox) -> bool:
        t = self.thresholds
        return self._comparable(box, previous) and (
            box.iou(previous) >= t.fragment_iou or distance(box, previous) <= t.fragment_center
        )

    def _anchor(self, person: _Person) -> BBox:
        return self._seats.get(person.seat, person.bbox) if person.seat is not None else person.bbox

    def _continuity(self, keyed: Mapping[int, Observation], ts: float) -> dict[int, _Person]:
        t = self.thresholds
        active = {
            person.key: person
            for person in self._records.values()
            if person.state != PresenceState.ABSENT and ts - person.last_seen <= t.fragment_s
        }
        matches = {key: active[key] for key in keyed if key in active}
        used = {person.person_id for person in matches.values()}
        covisible = {key: pending.covisible for key, pending in self._pending.items()}
        pairs = [
            (item.bbox.iou(person.bbox), -distance(item.bbox, person.bbox), key, person.person_id)
            for key, item in keyed.items()
            if key not in matches
            for person in self._records.values()
            if person.person_id not in used
            and person.person_id not in covisible.get(key, ())
            and ts - person.last_seen <= t.fragment_s
            and self._fragment(item.bbox, person.bbox)
        ]
        for _, _, key, person_id in sorted(pairs, reverse=True):
            if key not in matches and person_id not in used:
                matches[key] = self._records[person_id]
                used.add(person_id)
        return matches

    def _sample(
        self,
        frame: Frame,
        keyed: Mapping[int, Observation],
        active: set[int],
        embeddings: Mapping[int, FloatArray] | None,
        cached: Mapping[BBox, FloatArray] | None,
    ) -> dict[int, _Sample]:
        if embeddings is not None:
            return {
                key: _Sample(keyed[key].bbox, frame.timestamp, unit(vector))
                for key, vector in embeddings.items()
                if key in keyed and np.any(vector)
            }
        vectors: Mapping[int, FloatArray] = {}
        if cached is not None:
            vectors, self._cached_job = self._cached_job, {}
        elif self.worker is not None:
            try:
                vectors = self.worker.poll()
            except Exception:
                log.warning("appearance_inference_failed")
        samples = {
            key: _Sample(*self._submitted[key], vector)
            for key, vector in vectors.items()
            if key in self._submitted and np.any(vector)
        }
        t = self.thresholds
        self._sampled = {key: at for key, at in self._sampled.items() if key in keyed}
        requests = {
            key: item.bbox
            for key, item in keyed.items()
            if frame.timestamp - self._sampled.get(key, float("-inf"))
            >= (t.refresh_s if key in active else t.pending_sample_s)
        }
        if requests and cached is not None:
            self._cached_job = {key: cached[box] for key, box in requests.items() if box in cached}
        if requests and (
            cached is not None or (self.worker is not None and self.worker.submit(frame, requests))
        ):
            self._sampled.update(dict.fromkeys(requests, frame.timestamp))
            self._submitted = {key: (box, frame.timestamp) for key, box in requests.items()}
        return samples

    def _candidate(self, key: int, box: BBox, ts: float, live: set[int]) -> _Pending:
        t = self.thresholds
        pending = self._pending.get(key)
        if pending is None:
            carry = min(
                (
                    prior
                    for prior, item in self._pending.items()
                    if prior not in live
                    and ts - item.last_seen <= t.fragment_s
                    and item.last_seen < ts
                    and self._fragment(box, item.box)
                ),
                key=lambda prior: distance(box, self._pending[prior].box),
                default=None,
            )
            pending = self._pending.pop(carry) if carry is not None else None
        if pending is None:
            pending = _Pending(
                box, box, ts, ts, ts, deque(maxlen=t.gallery_size), _SeatDwell(deque(maxlen=t.seat_samples))
            )
        elif distance(box, pending.anchor) > t.seat_stability or not self._comparable(box, pending.anchor):
            pending.anchor, pending.since = box, ts
            pending.samples.clear()
        if (
            self._last_ts is not None
            and pending.last_seen < self._last_ts
            and ts - pending.last_seen >= t.left_after_s
        ):
            pending.visible_since = ts
            pending.dwell.reset()
        pending.box, pending.last_seen = box, ts
        self._pending[key] = pending
        return pending

    @staticmethod
    def _cosine(vector: FloatArray, gallery: Sequence[FloatArray]) -> float:
        return max(float(np.dot(vector, reference)) for reference in gallery)

    def _decide(
        self,
        item: Observation,
        pending: _Pending,
        ts: float,
        free: list[_Person],
    ) -> tuple[_Person | None, set[int]]:
        t = self.thresholds
        settled = not item.standing and ts - pending.since >= t.seat_settle_s
        same = []
        distinct = set()
        for person in free:
            anchor = self._anchor(person)
            samples = [sample for sample in pending.samples if self._comparable(sample.box, anchor)]
            if not samples or not person.gallery:
                continue
            gallery = list(person.gallery)
            scores = [self._cosine(sample.vector, gallery) for sample in samples]
            nearby = min(distance(item.bbox, anchor), distance(item.bbox, person.bbox))
            if nearby <= t.reid_radius:
                score = (
                    median(scores) if settled else scores[-1]
                ) - t.position_penalty * nearby / t.reid_radius
                if (settled and score >= t.settled_similarity) or (
                    not item.standing
                    and item.bbox.iou(anchor) >= t.immediate_iou
                    and score >= t.reid_similarity
                ):
                    same.append((score, person.person_id))
            if settled and len(scores) >= t.min_distinct_samples and max(scores) <= t.different_similarity:
                distinct.add(person.person_id)
        match = self._records[max(same)[1]] if same else None
        subject = self._records.get(self.enrolled) if self.enrolled is not None else None
        seat = self._seats.get(self._primary_seat) if self._primary_seat is not None else None
        if (
            match is None
            and subject is not None
            and subject in free
            and subject.state == PresenceState.ABSENT
            and seat is not None
            and settled
            and self._in_seat(item.bbox, seat)
            and not self._clearly_different([sample.vector for sample in pending.samples], subject)
        ):
            match = subject
            distinct.discard(subject.person_id)
        return match, distinct

    def _clearly_different(self, vectors: Sequence[FloatArray], subject: _Person) -> bool:
        """At least three appearance samples, all at or below the seat's strict similarity bar."""
        t = self.thresholds
        gallery = list(subject.gallery)
        if not gallery or len(vectors) < t.min_distinct_samples:
            return False
        return max(self._cosine(vector, gallery) for vector in vectors) <= t.seat_different_similarity

    def _subject(self, frame: Frame, visible: list[_Person]) -> None:
        if self.enrolled is None:
            self.primary_id = self.primary_id or (visible[0].person_id if visible else None)
            return
        enrolled = self._records[self.enrolled]
        seat = self._seats.get(self._primary_seat) if self._primary_seat is not None else None
        occupant = None
        if enrolled.state == PresenceState.ABSENT and seat is not None:
            candidates = [
                person
                for person in visible
                if not person.standing
                and self._in_seat(person.bbox, seat)
                # Seat-first: only a clearly different appearance is a different subject.
                and self._clearly_different(list(person.gallery), enrolled)
            ]
            occupant = min(candidates, key=lambda p: self._seat_distance(p.bbox, seat), default=None)
        if occupant is None:
            self._occupant = None
            self.primary_id, self.mismatch = self.enrolled, False
            return
        if self._occupant is None or self._occupant[0] != occupant.person_id:
            self._occupant = (occupant.person_id, frame.timestamp)
            self.primary_id, self.mismatch = self.enrolled, False
        if not self.mismatch and frame.timestamp - self._occupant[1] >= self.thresholds.subject_confirm_s:
            self.primary_id, self.mismatch = occupant.person_id, True
            self._event(frame, occupant, "subject_mismatch")

    def update(
        self,
        frame: Frame,
        observations: Sequence[Observation],
        embeddings: Mapping[int, FloatArray] | None = None,
        *,
        cached_appearance: Mapping[BBox, FloatArray] | None = None,
    ) -> list[TrackedPerson]:
        ts, t = frame.timestamp, self.thresholds
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError("Tracking timestamps must be nondecreasing within a session")
        self.events.clear()
        keyed = self._keys(observations[: self.limit])
        matches = self._continuity(keyed, ts)
        samples = self._sample(frame, keyed, set(matches), embeddings, cached_appearance)
        matched = {person.person_id for person in matches.values()}
        self._pending = {
            key: pending
            for key, pending in self._pending.items()
            if key not in matches and ts - pending.last_seen <= t.fragment_s
        }
        for missing in self._records.values():
            if (
                missing.person_id not in matched
                and missing.state != PresenceState.ABSENT
                and ts - missing.last_seen >= t.left_after_s
            ):
                missing.state, missing.absent_at = PresenceState.ABSENT, ts
                missing.dwell.reset()
                missing.pending_state = None
                self._event(frame, missing, "left")
        claimed = {
            person.seat: person.person_id
            for key, person in matches.items()
            if person.seat is not None
            and not keyed[key].standing
            and self._in_seat(keyed[key].bbox, self._seats[person.seat], t.seat_exit_margin)
        }
        live_keys = set(keyed)
        for key, item in keyed.items():
            person = matches.get(key)
            sample = samples.get(key)
            seated = None
            if person is None:
                pending = self._candidate(key, item.bbox, ts, live_keys)
                # Overlapping detections can be two raw boxes for the same person.
                overlapping = {
                    other.person_id
                    for other_key, other in matches.items()
                    if item.bbox.iou(keyed[other_key].bbox) >= t.immediate_iou
                }
                pending.covisible.update(matched - overlapping)
                settled = self._settled_box(pending.dwell, item.bbox, ts, blocked=item.standing)
                if (
                    sample is not None
                    and sample.at >= pending.since
                    and self._fragment(item.bbox, sample.box)
                ):
                    pending.samples.append(sample)
                incompatible = matched | pending.covisible
                free = [record for record in self._records.values() if record.person_id not in incompatible]
                person, different = self._decide(item, pending, ts, free)
                if person is None and (
                    overlapping or any(record.person_id not in different for record in free)
                ):
                    continue
                if person is None:
                    seat_id = (
                        self._available_seat(settled, claimed, self._next_id) if settled is not None else None
                    )
                    if seat_id is not None and settled is not None:
                        seated = (seat_id, settled)
                    elif ts - pending.visible_since < t.identity_confirm_s:
                        continue
                    person = _Person(
                        self._next_id,
                        key,
                        item.bbox,
                        ts,
                        pending.dwell,
                        gallery=deque(maxlen=t.gallery_size),
                        different_from=different,
                    )
                    person.gallery.extend(evidence.vector.copy() for evidence in pending.samples)
                    sample = None
                    self._records[person.person_id] = person
                    self._next_id += 1
                    self._event(frame, person, "appeared")
                self._pending.pop(key, None)
                matches[key] = person
                matched.add(person.person_id)
            if person.state == PresenceState.ABSENT:
                if person.absent_at is None:
                    raise RuntimeError("Absent person is missing its transition timestamp")
                seat = self._seats.get(person.seat) if person.seat is not None else None
                person.state = (
                    PresenceState.PRESENT
                    if not item.standing and seat is not None and self._in_seat(item.bbox, seat)
                    else PresenceState.AWAY
                )
                self._event(frame, person, "returned", absent_s=ts - person.absent_at)
                person.absent_at = None
            person.key, person.bbox, person.last_seen = key, item.bbox, ts
            person.standing = item.standing
            if (
                sample is not None
                and not item.standing
                and self._fragment(item.bbox, sample.box)
                and self._comparable(sample.box, self._anchor(person))
            ):
                person.gallery.append(sample.vector.copy())
            if seated is not None:
                self._assign_seat(frame, person, claimed, *seated)
            else:
                self._seating(frame, person, claimed)
        self._last_ts = ts
        self._subject(frame, list(matches.values()))
        primary = self.primary_id if self.enrolled is not None else None
        self.events[:] = [
            event.model_copy(update={"is_primary": event.person_id == primary}) for event in self.events
        ]
        return [
            TrackedPerson(
                person.person_id,
                person.bbox,
                person.state,
                keyed[key].track_id,
                person.seat,
                person.person_id == self.primary_id,
                keyed[key].pose_index,
                standing=keyed[key].standing,
            )
            for key, person in matches.items()
        ]

    def primary_candidate(
        self,
        visible: Sequence[TrackedPerson],
        observations: Sequence[Observation],
    ) -> Observation | None:
        if self.primary_id is None:
            return next(iter(observations), None)
        primary = self._records.get(self.primary_id)
        if primary is None or any(person.is_primary for person in visible):
            return None
        anchor = self._anchor(primary)
        eligible = {
            pending.box
            for pending in self._pending.values()
            if pending.last_seen == self._last_ts and primary.person_id not in pending.covisible
        }
        ranked = [
            (min(distance(item.bbox, primary.bbox), distance(item.bbox, anchor)), index, item)
            for index, item in enumerate(observations)
            if item.bbox in eligible
        ]
        best = min(ranked, default=None)
        return best[2] if best is not None and best[0] <= self.thresholds.reid_radius else None

    def close(self) -> None:
        if self.worker is not None:
            self.worker.close()
        self._records.clear()
        self._pending.clear()
        self._untracked.clear()
        self._sampled.clear()
        self._submitted.clear()
        self._cached_job.clear()
        self.events.clear()
