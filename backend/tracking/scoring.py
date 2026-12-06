"""Replayable interval scoring for the B3 clip acceptance set."""

import csv
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from scipy.optimize import linear_sum_assignment

from backend.core.events import PersonEvent, PhoneEpisodeEvent
from backend.core.types import PhoneInteraction, PresenceState


class ReplayPerson(BaseModel):
    person_id: int
    seat: int | None = None
    primary: bool = False
    phone: PhoneInteraction | None = None


class ReplayFrame(BaseModel):
    timestamp: float
    people: list[ReplayPerson]


class Replay(BaseModel):
    fingerprint: str
    frames: list[ReplayFrame]
    people: list[PersonEvent]
    episodes: list[PhoneEpisodeEvent]

    def intervals(self, seconds_per_frame: float) -> list[tuple[float, float, list[ReplayPerson]]]:
        origin = self.frames[0].timestamp
        times = [frame.timestamp - origin for frame in self.frames]
        return [
            (start, end, frame.people)
            for start, end, frame in zip(
                times, [*times[1:], times[-1] + seconds_per_frame], self.frames, strict=True
            )
        ]


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    person: str
    value: PresenceState | PhoneInteraction
    seat: int | None = None


def read_truth(path: Path, *, phone: bool = False) -> dict[str, list[Segment]]:
    clips: dict[str, list[Segment]] = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            start, end = float(row["start_s"]), float(row["end_s"])
            if not (0 <= start < end and isfinite(end) and Path(row["file"]).name == row["file"]):
                raise ValueError(f"{path}: invalid segment {row}")
            value = PhoneInteraction(row["interaction"]) if phone else PresenceState(row["state"])
            clips[row["file"]].append(
                Segment(start, end, row["person"], value, int(row["seat"]) if row.get("seat") else None)
            )
    for clip, rows in clips.items():
        rows.sort(key=lambda row: (row.person, row.start))
        for previous, current in pairwise(rows):
            if previous.person == current.person and previous.end > current.start:
                raise ValueError(f"{path}: overlapping labels for {clip} / {current.person}")
    return dict(clips)


def intersection(start: float, end: float, left: float, right: float) -> float:
    return max(0.0, min(end, right) - max(start, left))


def identity_map(replay: Replay, truth: Sequence[Segment], period: float) -> dict[str, int]:
    """Match names to session IDs once, using overlap and seat/primary anchors."""
    wanted = sorted({row.person for row in truth})
    ids = sorted({event.person_id for event in replay.people})
    weights = np.zeros((len(wanted), len(ids)), dtype=np.float64)
    for start, end, people in replay.intervals(period):
        for row in truth:
            overlap = intersection(start, end, row.start, row.end)
            if row.value == PresenceState.ABSENT or not overlap:
                continue
            for person in people:
                seat_match = row.seat is not None and row.seat == person.seat
                anchored = row.person == "A" and person.primary
                weights[wanted.index(row.person), ids.index(person.person_id)] += overlap * (
                    1 + int(seat_match) + int(anchored)
                )
    i, j = linear_sum_assignment(weights, maximize=True)
    return {wanted[a]: ids[b] for a, b in zip(i, j, strict=True) if weights[a, b] > 0}


@dataclass
class Seconds:
    correct: float = 0.0
    total: float = 0.0

    def __str__(self) -> str:
        return (
            f"{self.correct / self.total:.1%} ({self.correct:.2f}/{self.total:.2f} s)"
            if self.total
            else "n/a"
        )


def presence(
    replay: Replay, truth: Sequence[Segment], ids: dict[str, int], period: float
) -> dict[str, Seconds]:
    origin = replay.frames[0].timestamp
    end = replay.frames[-1].timestamp - origin + period
    by_person: dict[int, list[tuple[float, PresenceState]]] = defaultdict(list)
    for event in replay.people:
        by_person[event.person_id].append((event.timestamp.timestamp() - origin, event.state))
    result: dict[str, Seconds] = defaultdict(Seconds)
    for row in truth:
        score = result[row.person]
        score.total += row.end - row.start
        identity = ids.get(row.person)
        if identity is None:
            continue
        events = by_person[identity]
        for (start, state), (stop, _) in zip(
            events, [*events[1:], (end, PresenceState.ABSENT)], strict=False
        ):
            if state == row.value:
                score.correct += intersection(start, stop, row.start, row.end)
    return dict(result)


@dataclass(frozen=True)
class Span:
    person: str | int
    start: float
    end: float


def group_episodes(segments: Sequence[Segment]) -> list[Span]:
    spans: list[Span] = []
    for row in sorted(segments, key=lambda segment: (segment.person, segment.start)):
        if spans and spans[-1].person == row.person and spans[-1].end == row.start:
            prior = spans.pop()
            spans.append(Span(row.person, prior.start, row.end))
        else:
            spans.append(Span(row.person, row.start, row.end))
    return spans


@dataclass
class ClipMetrics:
    mapping: dict[str, int]
    presence: dict[str, Seconds]
    primary_switches: int
    episode_matches: int
    episode_truth: int
    episode_predictions: int
    focused_starts: list[float]
    interaction: dict[PhoneInteraction, Seconds] = field(default_factory=dict)


def score_clip(
    replay: Replay,
    people: Sequence[Segment],
    phone: Sequence[Segment],
    focused: Sequence[tuple[float, float]],
    period: float,
) -> ClipMetrics:
    origin = replay.frames[0].timestamp
    ids = identity_map(replay, people, period)
    expected = group_episodes(phone)
    predicted = [
        Span(event.person_id, event.started_at.timestamp() - origin, event.ended_at.timestamp() - origin)
        for event in replay.episodes
        if event.event == "ended" and event.ended_at is not None
    ]
    iou = np.zeros((len(expected), len(predicted)))
    for a, expected_span in enumerate(expected):
        for b, actual in enumerate(predicted):
            if ids.get(str(expected_span.person)) == actual.person:
                overlap = intersection(expected_span.start, expected_span.end, actual.start, actual.end)
                union = max(expected_span.end, actual.end) - min(expected_span.start, actual.start)
                iou[a, b] = overlap / union if union else 0.0
    # Maximize count at the acceptance threshold before using IoU to break ties.
    i, j = linear_sum_assignment(np.where(iou >= 0.5, 1.0 + iou / (1 + min(iou.shape)), 0.0), maximize=True)
    matches = sum(bool(iou[a, b] >= 0.5) for a, b in zip(i, j, strict=True))
    focused_starts = [
        span.start for span in predicted if any(start <= span.start < end for start, end in focused)
    ]
    primary_ids = [person.person_id for frame in replay.frames for person in frame.people if person.primary]
    switches = sum(a != b for a, b in pairwise(primary_ids))
    interactions: dict[PhoneInteraction, Seconds] = defaultdict(Seconds)
    intervals = replay.intervals(period)
    for row in phone:
        assert isinstance(row.value, PhoneInteraction)
        rate = interactions[row.value]
        rate.total += row.end - row.start
        identity = ids.get(row.person)
        for start, end, tracks in intervals:
            if any(person.person_id == identity and person.phone == row.value for person in tracks):
                rate.correct += intersection(start, end, row.start, row.end)
    return ClipMetrics(
        ids,
        presence(replay, people, ids, period),
        switches,
        matches,
        len(expected),
        len(predicted),
        focused_starts,
        dict(interactions),
    )
