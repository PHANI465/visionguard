"""Factories for building contract objects in tests without any ML models.

OWNED BY THE LEAD. Streams use these so B can test against realistic
FusedFeatures before A's real perceptor exists.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import numpy as np

from backend.core.features import FEATURE_DIM, FEATURE_INDEX
from backend.core.types import (
    POSE_NUM_LANDMARKS,
    BBox,
    Frame,
    FusedFeatures,
    GazeResult,
    ObjectsResult,
    PersonPose,
    PoseResult,
    Signals,
)


def make_frame(
    sequence: int = 0,
    timestamp: float = 1_700_000_000.0,
    width: int = 640,
    height: int = 360,
    source_id: str = "test",
) -> Frame:
    return Frame(
        image=np.zeros((height, width, 3), dtype=np.uint8),
        timestamp=timestamp,
        source_id=source_id,
        sequence=sequence,
    )


def make_fused(
    sequence: int = 0,
    timestamp: float = 1_700_000_000.0,
    *,
    signals: Signals | None = None,
    vector: np.ndarray[Any, Any] | None = None,
    slots: dict[str, float] | None = None,
    rng: np.random.Generator | None = None,
    noise: float = 0.0,
    **signal_overrides: Any,
) -> FusedFeatures:
    """Build a FusedFeatures.

    * ``signals`` / ``**signal_overrides`` set Signals fields (overrides win).
    * ``slots`` sets named feature-vector slots (see backend.core.features).
    * ``noise`` adds N(0, noise) to the vector (needs ``rng`` for determinism).
    Defaults describe a present, centered, focused subject.
    """
    base = signals or Signals(
        person_count=1,
        pose_present=True,
        face_present=True,
        face_count=1,
        head_yaw_deg=0.0,
        head_pitch_deg=0.0,
        head_roll_deg=0.0,
        gaze_region=4,
        gaze_stability=1.0,
        ear=0.3,
        mar=0.05,
        posture="upright",
    )
    sig = replace(base, **signal_overrides) if signal_overrides else base

    vec = np.zeros(FEATURE_DIM, dtype=np.float32) if vector is None else vector.astype(np.float32).copy()
    if vector is None:
        vec[FEATURE_INDEX["pose_present"]] = float(sig.pose_present)
        vec[FEATURE_INDEX["face_present"]] = float(sig.face_present)
        vec[FEATURE_INDEX["head_yaw"]] = (sig.head_yaw_deg or 0.0) / 90.0
        vec[FEATURE_INDEX["head_pitch"]] = (sig.head_pitch_deg or 0.0) / 90.0
        vec[FEATURE_INDEX["head_roll"]] = (sig.head_roll_deg or 0.0) / 90.0
        vec[FEATURE_INDEX["ear"]] = sig.ear or 0.0
        vec[FEATURE_INDEX["mar"]] = sig.mar or 0.0
        vec[FEATURE_INDEX["obj_phone"]] = 0.8 if sig.phone_visible else 0.0
        vec[FEATURE_INDEX["obj_book"]] = 0.8 if sig.book_visible else 0.0
        vec[FEATURE_INDEX["extra_persons"]] = min(max(sig.person_count - 1, 0), 3) / 3.0
    for name, value in (slots or {}).items():
        vec[FEATURE_INDEX[name]] = value
    if noise > 0:
        gen = rng or np.random.default_rng(0)
        vec = (vec + gen.normal(0.0, noise, FEATURE_DIM)).astype(np.float32)

    persons = []
    if sig.pose_present:
        kp = np.zeros((POSE_NUM_LANDMARKS, 4), dtype=np.float32)
        kp[:, :2] = 0.5
        kp[:, 3] = 1.0
        persons = [PersonPose(keypoints=kp, bbox=BBox(0.3, 0.1, 0.7, 0.95), score=0.9, track_id=1)]
    face_bbox = BBox(0.45, 0.15, 0.58, 0.35) if sig.face_present else None
    return FusedFeatures(
        sequence=sequence,
        timestamp=timestamp,
        source_id="test",
        vector=vec,
        signals=sig,
        pose=PoseResult(sequence=sequence, persons=persons, primary_features=None),
        gaze=GazeResult(
            sequence=sequence,
            face_detected=sig.face_present,
            face_count=sig.face_count,
            face_bbox=face_bbox,
            yaw_deg=sig.head_yaw_deg,
            pitch_deg=sig.head_pitch_deg,
            roll_deg=sig.head_roll_deg,
            gaze_region=sig.gaze_region,
            off_screen=sig.gaze_off_screen,
            stability=sig.gaze_stability,
            ear=sig.ear,
            mar=sig.mar,
            eyes_closed=sig.eyes_closed,
        ),
        objects=ObjectsResult(sequence=sequence, detections=[], persons=[], person_count=sig.person_count),
        frame_size=(640, 360),
        latency_ms={"total": 50.0},
    )


def fused_stream(
    n: int, fps: float = 5.0, start_ts: float = 1_700_000_000.0, start_seq: int = 0, **kwargs: Any
) -> Iterator[FusedFeatures]:
    """Yield ``n`` consecutive frames at ``fps`` with the same signal overrides."""
    for i in range(n):
        yield make_fused(start_seq + i, start_ts + i / fps, **kwargs)
