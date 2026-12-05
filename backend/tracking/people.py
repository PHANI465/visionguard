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
from backend.tracking.association import Observation, match_boxes

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class TrackingThresholds:
    left_after_s: float = 0.6
    reid_wait_s: float = 0.6
    reid_similarity: float = 0.92
    reid_radius: float = 0.35
    position_penalty: float = 0.12
    untracked_iou: float = 0.35
    refresh_s: float = 2.0
    gallery_size: int = 4
    seat_settle_s: float = 1.4
    seat_stability: float = 0.08
    seat_min_radius: float = 0.07
    seat_width_fraction: float = 0.40
    seat_height_fraction: float = 0.32
    seat_exit_margin: float = 1.25
    presence_confirm_s: float = 0.4
    subject_confirm_s: float = 1.4
    seat_samples: int = 24


@dataclass(slots=True)
class _Person:
    person_id: int
    key: int
    bbox: BBox
    last_seen: float
    state: PresenceState = PresenceState.AWAY
    seat: int | None = None
    standing: bool = False
    absent_at: float | None = None
    stable_at: float | None = None
    stable_box: BBox | None = None
    pending_state: PresenceState | None = None
    pending_at: float = 0.0
    gallery: deque[FloatArray] = field(default_factory=deque, repr=False)
    samples: deque[BBox] = field(default_factory=deque)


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
        self._pending: dict[int, float] = {}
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

    def _presence(self, frame: Frame, person: _Person, state: PresenceState) -> None:
        if person.state != state:
            person.state = state
            self._event(frame, person, "state_changed")
        person.pending_state = None

    def _seating(self, frame: Frame, person: _Person) -> None:
        ts, box, t = frame.timestamp, person.bbox, self.thresholds
        seat = self._seats.get(person.seat) if person.seat is not None else None
        limit = t.seat_exit_margin if person.state == PresenceState.PRESENT else 1.0
        inside = not person.standing and seat is not None and self._seat_distance(box, seat) <= limit
        desired = PresenceState.PRESENT if inside else PresenceState.AWAY
        if desired == person.state:
            person.pending_state = None
        elif person.pending_state != desired:
            person.pending_state, person.pending_at = desired, ts
        elif ts - person.pending_at >= t.presence_confirm_s:
            self._presence(frame, person, desired)
        if inside or person.standing:
            person.samples.clear()
            person.stable_box = None
            return
        if person.stable_box is None or distance(box, person.stable_box) > t.seat_stability:
            person.stable_box, person.stable_at = box, ts
            person.samples.clear()
        person.samples.append(box)
        if person.stable_at is None or ts - person.stable_at < t.seat_settle_s:
            return
        settled = median_box(list(person.samples))
        nearest = min(self._seats, key=lambda i: self._seat_distance(settled, self._seats[i]), default=None)
        if nearest is None or self._seat_distance(settled, self._seats[nearest]) > 1.0:
            nearest = len(self._seats) + 1
            self._seats[nearest] = settled
        old = person.seat
        person.seat = nearest
        if self.enrolled is None:
            self.enrolled, self.primary_id, self._primary_seat = person.person_id, person.person_id, nearest
        self._presence(frame, person, PresenceState.PRESENT)
        if old != nearest:
            self._event(frame, person, "seat_changed", previous_seat=old)

    def _participants(
        self, keyed: Mapping[int, Observation], vectors: Mapping[int, FloatArray]
    ) -> dict[int, _Person]:
        active = {p.key: p for p in self._records.values() if p.state != PresenceState.ABSENT}
        matches = {key: active[key] for key in keyed if key in active}
        used = {person.person_id for person in matches.values()}
        free = [person for person in self._records.values() if person.person_id not in used]
        pairs = []
        t = self.thresholds
        for key, item in keyed.items():
            if key in matches:
                continue
            for person in free:
                nearby = distance(item.bbox, person.bbox)
                if nearby > t.reid_radius:
                    continue
                if person.state != PresenceState.ABSENT and (key < 0 or person.key < 0):
                    overlap = item.bbox.iou(person.bbox)
                    if overlap >= t.untracked_iou:
                        pairs.append((overlap, key, person.person_id))
                        continue
                vec = vectors.get(key)
                if vec is not None and person.gallery:
                    similarity = max(float(np.dot(vec, item)) for item in person.gallery)
                    score = similarity - t.position_penalty * nearby / t.reid_radius
                    if score >= t.reid_similarity:
                        pairs.append((score, key, person.person_id))
        for _, key, person_id in sorted(pairs, reverse=True):
            if key not in matches and person_id not in used:
                matches[key] = self._records[person_id]
                used.add(person_id)
        return matches

    def _subject(self, frame: Frame, visible: list[_Person]) -> None:
        if self.enrolled is None:
            self.primary_id = self.primary_id or (visible[0].person_id if visible else None)
            return
        enrolled = self._records[self.enrolled]
        seat = self._seats.get(self._primary_seat) if self._primary_seat is not None else None
        occupant = None
        if enrolled.state == PresenceState.ABSENT and seat is not None:
            candidates = [p for p in visible if not p.standing and self._seat_distance(p.bbox, seat) <= 1.0]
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
        self._last_ts = ts
        self.events.clear()
        keyed = self._keys(observations[: self.limit])
        vectors = {key: unit(value) for key, value in (embeddings or {}).items()}
        if cached_appearance is not None:
            vectors = {
                key: cached_appearance[item.bbox]
                for key, item in keyed.items()
                if item.bbox in cached_appearance
            }
        elif self.worker is not None:
            try:
                vectors = self.worker.poll()
            except Exception:
                log.warning("appearance_inference_failed")
            self._sampled = {key: value for key, value in self._sampled.items() if key in keyed}
            requests = {
                key: item.bbox
                for key, item in keyed.items()
                if ts - self._sampled.get(key, float("-inf")) >= t.refresh_s
            }
            if self.worker.submit(frame, requests):
                self._sampled.update(dict.fromkeys(requests, ts))
        matches = self._participants(keyed, vectors)
        matched = {p.person_id for p in matches.values()}
        self._pending = {
            key: value for key, value in self._pending.items() if key in keyed and key not in matches
        }
        for missing in self._records.values():
            if (
                missing.person_id not in matched
                and missing.state != PresenceState.ABSENT
                and ts - missing.last_seen >= t.left_after_s
            ):
                missing.state, missing.absent_at = PresenceState.ABSENT, ts
                missing.samples.clear()
                missing.stable_box = None
                missing.pending_state = None
                self._event(frame, missing, "left")
        for key, item in keyed.items():
            person = matches.get(key)
            if person is None:
                waiting = (
                    self.worker is not None
                    and key not in vectors
                    and any(
                        p.person_id not in matched
                        and p.gallery
                        and distance(item.bbox, p.bbox) <= t.reid_radius
                        for p in self._records.values()
                    )
                )
                if waiting and ts - self._pending.setdefault(key, ts) < t.reid_wait_s:
                    continue
                self._pending.pop(key, None)
                person = _Person(
                    self._next_id,
                    key,
                    item.bbox,
                    ts,
                    gallery=deque(maxlen=t.gallery_size),
                    samples=deque(maxlen=t.seat_samples),
                )
                self._records[person.person_id] = person
                self._next_id += 1
                matches[key] = person
                matched.add(person.person_id)
                self._event(frame, person, "appeared")
            elif person.state == PresenceState.ABSENT:
                if person.absent_at is None:
                    raise RuntimeError("Absent person is missing its transition timestamp")
                seat = self._seats.get(person.seat) if person.seat is not None else None
                person.state = (
                    PresenceState.PRESENT
                    if not item.standing and seat is not None and self._seat_distance(item.bbox, seat) <= 1.0
                    else PresenceState.AWAY
                )
                self._event(frame, person, "returned", absent_s=ts - person.absent_at)
                person.absent_at = None
            person.key, person.bbox, person.last_seen = key, item.bbox, ts
            person.standing = item.standing
            if key in vectors and np.any(vectors[key]):
                person.gallery.append(vectors[key].copy())
            self._seating(frame, person)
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
            )
            for key, person in matches.items()
        ]

    def close(self) -> None:
        if self.worker is not None:
            self.worker.close()
        self._records.clear()
        self._pending.clear()
        self._untracked.clear()
        self._sampled.clear()
        self.events.clear()
