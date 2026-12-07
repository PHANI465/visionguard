"""Hand activity over the last couple of seconds: thumb-scrolling, writing, moving or still.

Each visible hand is followed by position. Scrolling is the thumb tip moving relative to the
knuckles (world landmarks) while the hand itself stays put and the other fingers do not move
as much: a phone held in the palm. Writing is a pen grip (thumb on index tip) that moves. Speeds
are in palm widths per second, so they do not depend on how far the hand is from the camera.
Durations use frame timestamps.
"""

from __future__ import annotations

import itertools
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from backend.core.types import FloatArray, HandActivity, HandObservation
from backend.hands.gestures import INDEX_MCP, INDEX_TIP, PINKY_MCP, THUMB_TIP

_OTHER_TIPS = (12, 16, 20)
_PRIORITY = (HandActivity.SCROLLING, HandActivity.WRITING, HandActivity.MOVING, HandActivity.STILL)


@dataclass(frozen=True)
class HandMotionThresholds:
    window_s: float = 2.0
    min_span_s: float = 0.8  # less history than this is never scrolling or writing
    max_gap_s: float = 0.6  # a hand unseen for longer starts a new history
    match_palms: float = 2.5  # the same hand moved at most this many palm widths between frames
    still_speed: float = 0.3  # wrist, palm widths per second in the image; slower is still
    scroll_wrist_speed: float = 1.0  # the hand holding the phone stays roughly put
    scroll_thumb_speed: float = 0.5  # thumb tip relative to the knuckles
    scroll_thumb_ratio: float = 2.0  # thumb motion over the other fingertips' motion
    writing_pinch: float = 0.5  # share of samples in a pen grip


@dataclass(frozen=True)
class _Sample:
    ts: float
    wrist: FloatArray  # image, in frame heights
    tip: FloatArray  # index tip, image, in frame heights
    palm: float  # image palm width, in frame heights
    thumb: FloatArray  # world thumb tip relative to the index knuckle, in palm widths
    others: FloatArray  # (3, 3) world middle/ring/pinky tips relative to the index knuckle
    pinched: bool


@dataclass(eq=False)  # identity: tracks are matched and removed by object
class _Track:
    samples: deque[_Sample] = field(default_factory=deque)

    @property
    def last(self) -> _Sample:
        return self.samples[-1]


def _path(points: Sequence[FloatArray]) -> float:
    return float(sum(np.linalg.norm(b - a) for a, b in itertools.pairwise(points)))


def _sample(hand: HandObservation, ts: float, aspect: float) -> _Sample | None:
    image = hand.landmarks[:, :2] * np.array([aspect, 1.0], dtype=np.float32)
    world = hand.world
    palm_image = float(np.linalg.norm(image[INDEX_MCP] - image[PINKY_MCP]))
    palm_world = float(np.linalg.norm(world[INDEX_MCP] - world[PINKY_MCP]))
    if palm_image <= 0 or palm_world <= 0:
        return None
    knuckle = world[INDEX_MCP]
    return _Sample(
        ts,
        image[0],
        image[INDEX_TIP],
        palm_image,
        (world[THUMB_TIP] - knuckle) / palm_world,
        (world[list(_OTHER_TIPS)] - knuckle) / palm_world,
        hand.pinched,
    )


def activity(samples: Sequence[_Sample], t: HandMotionThresholds) -> HandActivity:
    span = samples[-1].ts - samples[0].ts
    if len(samples) < 2 or span <= 0:
        return HandActivity.STILL
    palm = float(np.mean([s.palm for s in samples]))
    wrist = _path([s.wrist for s in samples]) / palm / span
    if span >= t.min_span_s:
        thumb = _path([s.thumb for s in samples]) / span
        others = float(np.mean([_path([s.others[i] for s in samples]) for i in range(3)])) / span
        pinch = sum(s.pinched for s in samples) / len(samples)
        if (
            wrist <= t.scroll_wrist_speed
            and thumb >= t.scroll_thumb_speed
            and thumb >= t.scroll_thumb_ratio * others
            and pinch < t.writing_pinch
        ):
            return HandActivity.SCROLLING
        tip = _path([s.tip for s in samples]) / palm / span
        if pinch >= t.writing_pinch and tip >= t.still_speed:
            return HandActivity.WRITING
    return HandActivity.MOVING if wrist > t.still_speed else HandActivity.STILL


class HandMotion:
    """Follows the primary's hands between frames. Not thread-safe."""

    def __init__(self, thresholds: HandMotionThresholds = HandMotionThresholds()) -> None:
        self.thresholds = thresholds
        self._tracks: list[_Track] = []

    def update(self, ts: float, hands: Sequence[HandObservation], aspect: float) -> HandActivity:
        t = self.thresholds
        self._tracks = [track for track in self._tracks if ts - track.last.ts <= t.max_gap_s]
        free = list(self._tracks)
        seen: list[_Track] = []
        for hand in hands:
            sample = _sample(hand, ts, aspect)
            if sample is None:
                continue
            reach = t.match_palms * sample.palm
            nearest = min(
                free, key=lambda track: float(np.linalg.norm(track.last.wrist - sample.wrist)), default=None
            )
            if nearest is not None and float(np.linalg.norm(nearest.last.wrist - sample.wrist)) <= reach:
                free.remove(nearest)
                track = nearest
            else:
                track = _Track()
                self._tracks.append(track)
            track.samples.append(sample)
            while ts - track.samples[0].ts > t.window_s:
                track.samples.popleft()
            seen.append(track)
        if not seen:
            return HandActivity.NONE
        found = {activity(list(track.samples), t) for track in seen}
        return next(item for item in _PRIORITY if item in found)
