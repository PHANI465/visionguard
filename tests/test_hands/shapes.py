"""Synthetic hand landmarks for tests: MediaPipe's 21 points in a known shape.

World landmarks are metres with the fingers pointing towards -y (up in the image). A straight
finger keeps its direction; a curled one turns 80 degrees at each of its two middle joints.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import numpy as np

from backend.core.types import BBox, FloatArray, HandObservation
from backend.hands.gestures import classify, fingers

FINGER_NAMES = ("index", "middle", "ring", "pinky")
_MCP_X = (-0.03, -0.01, 0.01, 0.03)  # palm width 0.06 m
_BONES = (0.04, 0.025, 0.02)
_TURNS = {"straight": (0.0, 0.0, 0.0), "curled": (0.0, 80.0, 160.0), "half": (0.0, 35.0, 70.0)}

Thumb = Literal["out", "tucked", "pinch"]


def _finger(mcp: FloatArray, turns: tuple[float, float, float]) -> list[FloatArray]:
    points = [mcp]
    for length, angle in zip(_BONES, turns, strict=True):
        rad = np.radians(angle)
        direction = np.array([0.0, -np.cos(rad), np.sin(rad)])
        points.append(points[-1] + length * direction)
    return points[1:]


def hand_world(
    straight: Iterable[str] = FINGER_NAMES, thumb: Thumb = "tucked", half: Iterable[str] = ()
) -> FloatArray:
    """(21, 3) world landmarks: fingers in ``straight`` are straight, in ``half`` half bent,
    the rest curled."""
    up, partly = set(straight), set(half)
    points = np.zeros((21, 3))
    for index, (name, x) in enumerate(zip(FINGER_NAMES, _MCP_X, strict=True)):
        mcp = np.array([x, -0.09, 0.0])
        shape = "straight" if name in up else "half" if name in partly else "curled"
        start = 5 + 4 * index
        points[start] = mcp
        points[start + 1 : start + 4] = _finger(mcp, _TURNS[shape])
    points[1] = (-0.035, -0.02, 0.0)
    points[2] = (-0.055, -0.045, 0.0)
    if thumb == "out":
        direction = np.array([-0.6, -0.8, 0.0])
        points[3] = points[2] + 0.03 * direction
        points[4] = points[3] + 0.025 * direction
    elif thumb == "tucked":
        points[3] = (-0.045, -0.07, 0.01)
        points[4] = (-0.025, -0.075, 0.02)
    else:
        points[4] = points[8]
        points[3] = (points[2] + points[4]) / 2
    return points.astype(np.float32)


def make_hand(
    world: FloatArray,
    center: tuple[float, float] = (0.5, 0.6),
    scale: float = 1.5,
    *,
    side: str = "right",
    primary: bool = False,
) -> HandObservation:
    """A hand whose image landmarks are the world shape scaled and placed at ``center``."""
    image = np.zeros((21, 3), dtype=np.float32)
    image[:, :2] = world[:, :2] * scale + np.asarray(center) - world[:, :2].mean(axis=0) * scale
    xy = image[:, :2]
    shape = fingers(world)
    return HandObservation(
        landmarks=image,
        world=world,
        side=side,
        score=0.99,
        bbox=BBox(*xy.min(axis=0).tolist(), *xy.max(axis=0).tolist()),
        gesture=classify(shape),
        fingers_extended=shape.extended,
        pinched=shape.pinched,
        primary=primary,
    )
