"""Suspicious down-glances: repeated head-down looks with still hands (W4 decision 4).

A glance is a continuous head-down run (pitch at or below ``pitch_deg``; face dropouts up to
``max_gap_s`` are bridged). It counts once it lasts ``min_s`` unless the wrists showed a writing
pattern during it. The signal is the number of counted glances in the last ``window_s``. A rule
compares it (``down_glances >= 3``); a glance alone is never phone use.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

from backend.core.features import FEATURE_INDEX
from backend.core.types import FusedFeatures, HandActivity


@dataclass(frozen=True)
class GlanceThresholds:
    pitch_deg: float = -20.0  # the heuristic's writing pitch: below a laptop screen's bottom edge
    min_s: float = 2.0
    window_s: float = 60.0
    max_gap_s: float = 0.6
    # Writing: this fraction of intervals has a below-shoulder wrist moving in the writing band
    # (shoulder widths per second). Same band as HeuristicThresholds.wrist_min/max_speed.
    writing_motion: float = 0.5
    wrist_min_speed: float = 0.02
    wrist_max_speed: float = 0.8


_WRISTS = ((15, 11), (16, 12))  # (wrist, same-side shoulder) pose landmark indices


def writing_interval(before: FusedFeatures, after: FusedFeatures, t: GlanceThresholds) -> bool:
    if after.signals.hand_activity == HandActivity.WRITING:  # a pen grip seen by the hand model
        return True
    dt = after.timestamp - before.timestamp
    if dt <= 0 or not (before.signals.pose_present and after.signals.pose_present):
        return False
    for wrist, shoulder in _WRISTS:
        x, y = FEATURE_INDEX[f"pose_{wrist}_x"], FEATURE_INDEX[f"pose_{wrist}_y"]
        moved = after.vector[[x, y]] - before.vector[[x, y]]
        speed = float(np.linalg.norm(moved)) / dt
        below = after.vector[y] > after.vector[FEATURE_INDEX[f"pose_{shoulder}_y"]]
        if below and t.wrist_min_speed <= speed <= t.wrist_max_speed:
            return True
    return False


class GlanceCounter:
    def __init__(self, thresholds: GlanceThresholds = GlanceThresholds()) -> None:
        self.thresholds = thresholds
        self._counted: deque[float] = deque()
        self._start: float | None = None
        self._last_down = 0.0
        self._intervals = self._writing = 0
        self._done = False
        self._previous: FusedFeatures | None = None

    def update(self, fused: FusedFeatures) -> int:
        t, ts = self.thresholds, fused.timestamp
        pitch = fused.signals.head_pitch_deg
        if pitch is not None and pitch <= t.pitch_deg:
            if self._start is None or ts - self._last_down > t.max_gap_s:
                self._start, self._intervals, self._writing, self._done = ts, 0, 0, False
            elif self._previous is not None:
                self._intervals += 1
                self._writing += writing_interval(self._previous, fused, t)
            self._last_down = ts
            still = self._intervals == 0 or self._writing / self._intervals < t.writing_motion
            if not self._done and ts - self._start >= t.min_s and still:
                self._counted.append(ts)
                self._done = True
        elif self._start is not None and (pitch is not None or ts - self._last_down > t.max_gap_s):
            self._start = None
        self._previous = fused
        while self._counted and ts - self._counted[0] > t.window_s:
            self._counted.popleft()
        return len(self._counted)
