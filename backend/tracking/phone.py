"""Per-person phone evidence and timestamp-based episodes."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import hypot
from statistics import fmean, pstdev
from uuid import UUID, uuid4

from backend.core.events import PhoneEpisodeEvent, ts_to_dt
from backend.core.types import (
    BBox,
    Frame,
    ObjectClass,
    ObjectDetection,
    PersonPose,
    PhoneInteraction,
    TrackedPerson,
)
from backend.core.types import PoseLandmark as L
from backend.tracking.association import fraction_inside


@dataclass(frozen=True)
class PhoneThresholds:
    min_start_s: float = 1.6
    # Opening still needs sustained evidence. Established use can survive occlusion.
    start_gap_s: float = 0.6
    # Post-hold dropout max was 2.592 s. Allow one additional 5 FPS frame.
    max_gap_s: float = 2.8
    min_overlap: float = 0.35
    upper_body_fraction: float = 0.30
    landmark_visibility: float = 0.5
    hand_distance: float = 0.12
    face_distance: float = 0.55
    text_pitch: float = -14.0
    browse_yaw: float = 10.0
    # A phone at the ear sits at head depth beside the face. Held up to show the camera, it is
    # nearer the lens and covers the face: larger than this many face areas is never a call.
    call_max_face_areas: float = 0.8
    call_side_offset: float = 1 / 3  # box centre at least this many face widths off the face centre
    # Speakerphone: a held phone plus sustained mouth movement (MAR) is a call too.
    talk_window_s: float = 2.0
    talk_mar_std: float = 0.08
    talk_mar_mean: float = 0.15
    talk_hold_s: float = 3.0


def _distance(point: tuple[float, float], box: BBox) -> float:
    x, y = point
    return hypot(max(box.x1 - x, x - box.x2, 0), max(box.y1 - y, y - box.y2, 0))


def handheld_owners(
    people: Sequence[TrackedPerson],
    detections: Sequence[ObjectDetection],
    confidence: float,
    thresholds: PhoneThresholds = PhoneThresholds(),
    *,
    poses: Sequence[PersonPose] = (),
) -> dict[int, int]:
    owners = {}
    for index, item in enumerate(detections):
        if item.confidence < confidence or item.label not in (ObjectClass.PHONE, ObjectClass.BOOK):
            continue
        ranked = []
        for person in people:
            overlap = fraction_inside(item.bbox, person.bbox)
            points = () if person.pose_index is None else _hands(poses[person.pose_index], thresholds)
            touching = any(
                _distance(point, item.bbox) <= person.bbox.height * thresholds.hand_distance
                for point in points
            )
            if overlap >= thresholds.min_overlap or (person.is_primary and touching):
                ranked.append(
                    (touching, overlap, -_distance(person.bbox.center, item.bbox), -person.person_id)
                )
        if ranked:
            owners[index] = -max(ranked)[-1]
    return owners


def _hands(pose: PersonPose, thresholds: PhoneThresholds) -> list[tuple[float, float]]:
    hand_landmarks = (L.LEFT_WRIST, L.RIGHT_WRIST, L.LEFT_INDEX, L.RIGHT_INDEX, L.LEFT_THUMB, L.RIGHT_THUMB)
    return [
        (float(x), float(y))
        for x, y, _, visibility in pose.keypoints[list(hand_landmarks)]
        if visibility >= thresholds.landmark_visibility
    ]


def interaction(
    person: TrackedPerson,
    box: BBox | None,
    pose: PersonPose | None,
    face: BBox | None,
    yaw: float | None,
    pitch: float | None,
    thresholds: PhoneThresholds = PhoneThresholds(),
) -> PhoneInteraction:
    """Classify one person's phone use in one frame.

    CALLING needs a visible ear (pose landmark) with the phone box, or a hand when no box was
    seen this frame, within ear range. A box that covers the face centre, sits in front of the
    face rather than beside it, or is larger than a phone at head depth is being shown to the
    camera, not held to the ear. Without a pose there is no ear evidence, so never CALLING.
    """
    t = thresholds
    if pose is None:
        return PhoneInteraction.HOLDING

    points = pose.keypoints
    ears = [
        tuple(map(float, points[i, :2]))
        for i in (L.LEFT_EAR, L.RIGHT_EAR)
        if points[i, 3] >= t.landmark_visibility
    ]
    hands = _hands(pose, t)
    chin = face.y2 if face else person.bbox.y1 + person.bbox.height * t.upper_body_fraction
    looking_down = pitch is not None and pitch <= t.text_pitch
    ear_range = (face.height if face else person.bbox.height * t.upper_body_fraction) * t.face_distance
    if box is None:
        if any(hypot(hx - ex, hy - ey) <= ear_range for hx, hy in hands for ex, ey in ears):
            return PhoneInteraction.CALLING
        if looking_down and any(y > chin for _, y in hands):
            return PhoneInteraction.TEXTING
        return PhoneInteraction.HOLDING

    near_hand = any(_distance((hx, hy), box) <= person.bbox.height * t.hand_distance for hx, hy in hands)
    x, y = box.center
    at_ear = any(_distance((ex, ey), box) <= ear_range for ex, ey in ears)
    shown = face is not None and (
        _distance(face.center, box) == 0
        or abs(x - face.center[0]) < face.width * t.call_side_offset
        or box.area > face.area * t.call_max_face_areas
    )
    if at_ear and not shown:
        return PhoneInteraction.CALLING
    if near_hand and y > chin and looking_down:
        return PhoneInteraction.TEXTING
    if (
        face
        and yaw is not None
        and abs(yaw) >= t.browse_yaw
        and yaw * (x - face.center[0]) > 0
        and _distance(face.center, box) <= face.height
    ):
        return PhoneInteraction.BROWSING
    return PhoneInteraction.HOLDING


class Speakerphone:
    """Held phone + sustained talking (mouth-aspect-ratio movement) for the primary person.

    Talking is MAR mean and spread over the last ``talk_window_s``, the same test the heuristic
    classifier uses for TALKING. Durations come from frame timestamps. Audio speech replaces MAR
    once the audio branch lands.
    """

    def __init__(self, thresholds: PhoneThresholds = PhoneThresholds()) -> None:
        self.thresholds = thresholds
        self._mar: deque[tuple[float, float]] = deque()
        self._since: float | None = None
        self._person: int | None = None

    def update(self, now: float, person_id: int | None, mar: float | None, holding: bool) -> bool:
        t = self.thresholds
        if person_id != self._person:
            self._person, self._since = person_id, None
            self._mar.clear()
        if mar is not None:
            self._mar.append((now, mar))
        while self._mar and now - self._mar[0][0] > t.talk_window_s:
            self._mar.popleft()
        values = [value for _, value in self._mar]
        talking = len(values) >= 2 and pstdev(values) > t.talk_mar_std and fmean(values) > t.talk_mar_mean
        if not (holding and talking):
            self._since = None
            return False
        if self._since is None:
            self._since = now
        return now - self._since >= t.talk_hold_s


@dataclass
class _Episode:
    start: float
    last: float
    kind: PhoneInteraction
    seconds: dict[PhoneInteraction, float] = field(default_factory=dict)
    id: UUID | None = None

    def extend(self, end: float) -> None:
        if end > self.last:
            self.seconds[self.kind] = self.seconds.get(self.kind, 0) + end - self.last
            self.last = end


class PhoneEpisodes:
    def __init__(self, thresholds: PhoneThresholds = PhoneThresholds()) -> None:
        self.thresholds = thresholds
        self.session_id = uuid4()
        self._episodes: dict[int, _Episode] = {}

    def _event(
        self, frame: Frame, person_id: int, episode: _Episode, *, ended: bool = False
    ) -> PhoneEpisodeEvent:
        assert episode.id is not None
        return PhoneEpisodeEvent(
            session_id=self.session_id,
            timestamp=ts_to_dt(frame.timestamp),
            episode_id=episode.id,
            person_id=person_id,
            event="ended" if ended else "started",
            started_at=ts_to_dt(episode.start),
            ended_at=ts_to_dt(episode.last) if ended else None,
            duration_s=episode.last - episode.start,
            interaction=max(episode.seconds, key=episode.seconds.__getitem__, default=episode.kind),
            interaction_seconds=episode.seconds.copy(),
            frame_number=frame.sequence,
        )

    def update(self, frame: Frame, evidence: dict[int, PhoneInteraction]) -> list[PhoneEpisodeEvent]:
        now = frame.timestamp
        events = []
        for person_id, pending in list(self._episodes.items()):
            gap = self.thresholds.start_gap_s if pending.id is None else self.thresholds.max_gap_s
            if now - pending.last > gap:
                if pending.id is not None:
                    events.append(self._event(frame, person_id, pending, ended=True))
                del self._episodes[person_id]

        for person_id, kind in evidence.items():
            episode = self._episodes.get(person_id)
            if episode is None:
                episode = self._episodes[person_id] = _Episode(now, now, kind)
            episode.extend(now)
            episode.kind = kind
            if episode.id is None and now - episode.start >= self.thresholds.min_start_s:
                episode.id = uuid4()
                events.append(self._event(frame, person_id, episode))
        return events

    def finish(self, frame: Frame | None) -> list[PhoneEpisodeEvent]:
        events = []
        if frame is not None:
            for person_id, episode in self._episodes.items():
                if episode.id is not None:
                    episode.extend(frame.timestamp)
                    events.append(self._event(frame, person_id, episode, ended=True))
        self._episodes.clear()
        return events
