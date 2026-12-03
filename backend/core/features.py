"""Versioned layout of the fused per-frame feature vector.

OWNED BY THE LEAD. The fusion module (stream A) *writes* vectors in this exact
order; the activity classifier and baseline model (stream B) *read* them by
slot name via ``FEATURE_INDEX``. Any change bumps ``FEATURE_SCHEMA_VERSION``
and invalidates trained activity models.

Layout v1 (114 floats, float32):

* ``pose_{i}_{x|y|z}`` for the 33 MediaPipe landmarks (99). Coordinates are
  centered on the shoulder midpoint and divided by shoulder width so they are
  invariant to camera distance and position. z is MediaPipe's relative depth
  divided by the same scale. All 0.0 when no pose.
* ``pose_present`` (1): 1.0 / 0.0.
* Face/gaze block (8): ``head_yaw``, ``head_pitch``, ``head_roll`` (degrees / 90,
  clipped to [-1, 1]), ``iris_dx``, ``iris_dy`` (-1..1), ``face_present``,
  ``ear`` (raw, typically 0..0.4), ``mar`` (raw, typically 0..1). Missing values = 0.0.
* Object block (6): ``obj_phone``, ``obj_book``, ``obj_cheat_sheet``,
  ``obj_second_screen``, ``obj_earbuds`` (max confidence of that class this frame,
  0.0 if absent) and ``extra_persons`` = min(person_count - 1, 3) / 3 (>= 0).
"""

from __future__ import annotations

from types import MappingProxyType

from backend.core.types import POSE_NUM_LANDMARKS

FEATURE_SCHEMA_VERSION = 1

_POSE_SLOTS = tuple(f"pose_{i}_{axis}" for i in range(POSE_NUM_LANDMARKS) for axis in ("x", "y", "z"))
_FACE_SLOTS = (
    "head_yaw",
    "head_pitch",
    "head_roll",
    "iris_dx",
    "iris_dy",
    "face_present",
    "ear",
    "mar",
)
_OBJECT_SLOTS = (
    "obj_phone",
    "obj_book",
    "obj_cheat_sheet",
    "obj_second_screen",
    "obj_earbuds",
    "extra_persons",
)

FEATURE_SCHEMA: tuple[str, ...] = (*_POSE_SLOTS, "pose_present", *_FACE_SLOTS, *_OBJECT_SLOTS)
FEATURE_DIM = len(FEATURE_SCHEMA)
FEATURE_INDEX = MappingProxyType({name: i for i, name in enumerate(FEATURE_SCHEMA)})

POSE_SLICE = slice(0, len(_POSE_SLOTS))
FACE_SLICE = slice(FEATURE_INDEX["head_yaw"], FEATURE_INDEX["mar"] + 1)
OBJECT_SLICE = slice(FEATURE_INDEX["obj_phone"], FEATURE_DIM)

# Compact, robust subset used by the per-session Gaussian baseline (see 00-ANALYSIS C7):
# upper-body landmarks only (legs are usually out of frame) + head pose + iris.
_BASELINE_LANDMARKS = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16)
BASELINE_SLOTS: tuple[str, ...] = (
    *(f"pose_{i}_{axis}" for i in _BASELINE_LANDMARKS for axis in ("x", "y")),
    "head_yaw",
    "head_pitch",
    "head_roll",
    "iris_dx",
    "iris_dy",
)
BASELINE_INDICES: tuple[int, ...] = tuple(FEATURE_INDEX[s] for s in BASELINE_SLOTS)

assert FEATURE_DIM == 114, FEATURE_DIM
