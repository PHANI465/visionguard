"""Static hand shape from the hand landmarker's world landmarks (metres, camera-oriented).

A finger is straight when its two middle joints barely bend and curled when they bend a lot;
angles make this independent of hand size, distance and rotation. Landmark indices follow
MediaPipe: 0 wrist, thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.core.types import FloatArray, HandGesture

THUMB = (1, 2, 3, 4)
FINGERS = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))  # index .. pinky
INDEX_MCP, PINKY_MCP, THUMB_TIP, INDEX_TIP = 5, 17, 4, 8


@dataclass(frozen=True)
class GestureThresholds:
    # Sum of the bends at the PIP and DIP joints (degrees between consecutive bone directions).
    straight_max_bend_deg: float = 50.0
    curled_min_bend_deg: float = 90.0
    thumb_straight_max_bend_deg: float = 40.0
    # Thumb tip away from the index knuckle, in palm widths (index to pinky knuckle). A thumb
    # tucked over a fist sits ~0.45 palm widths from it; thumbs-up ~0.8 or more.
    thumb_out: float = 0.7
    # Thumb tip on the index tip, in palm widths: a pen grip or an OK sign.
    pinch: float = 0.35


@dataclass(frozen=True)
class Fingers:
    straight: tuple[bool, bool, bool, bool]  # index, middle, ring, pinky
    curled: tuple[bool, bool, bool, bool]
    thumb_out: bool
    pinched: bool

    @property
    def extended(self) -> int:
        return sum(self.straight)


def _bend(points: FloatArray, chain: tuple[int, ...]) -> float:
    """Total turn in degrees along the bones of ``chain`` (0 for a straight finger)."""
    bones = np.diff(points[list(chain)], axis=0)
    lengths = np.linalg.norm(bones, axis=1)
    if (lengths <= 0).any():
        return 0.0
    unit = bones / lengths[:, None]
    cosines = np.clip((unit[:-1] * unit[1:]).sum(axis=1), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosines)).sum())


def fingers(world: FloatArray, t: GestureThresholds = GestureThresholds()) -> Fingers:
    palm = float(np.linalg.norm(world[INDEX_MCP] - world[PINKY_MCP]))
    i, m, r, p = (_bend(world, chain) for chain in FINGERS)
    thumb_far = palm > 0 and np.linalg.norm(world[THUMB_TIP] - world[INDEX_MCP]) / palm >= t.thumb_out
    straight, curled = t.straight_max_bend_deg, t.curled_min_bend_deg
    return Fingers(
        straight=(i <= straight, m <= straight, r <= straight, p <= straight),
        curled=(i >= curled, m >= curled, r >= curled, p >= curled),
        thumb_out=bool(thumb_far and _bend(world, THUMB) <= t.thumb_straight_max_bend_deg),
        pinched=bool(palm > 0 and np.linalg.norm(world[THUMB_TIP] - world[INDEX_TIP]) / palm <= t.pinch),
    )


def classify(f: Fingers) -> HandGesture:
    index, middle, ring, pinky = f.straight
    if middle and f.curled[0] and f.curled[2] and not (index or ring or pinky):
        return HandGesture.MIDDLE_FINGER
    if f.extended >= 4:
        return HandGesture.OPEN_PALM
    if f.pinched:
        return HandGesture.PINCH
    if f.straight == (True, False, False, False):
        return HandGesture.POINT
    if f.straight == (True, True, False, False):
        return HandGesture.PEACE
    if f.extended == 0 and f.thumb_out:
        return HandGesture.THUMB
    if all(f.curled):
        return HandGesture.FIST
    return HandGesture.OTHER
