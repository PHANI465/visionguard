"""Standing up in front of a desk webcam, where the legs are never visible.

Live test bc074b7f: standing up took the subject out of the frame top in about a second, and the
tracker's legs-extended test (association._standing) never fired. Here the seated shoulder line
is learned while the subject sits in their seat; standing is the shoulders rising well above it
(less if the head has already left the frame top). Durations use frame timestamps.
"""

from dataclasses import dataclass

import numpy as np

from backend.core.types import PersonPose
from backend.core.types import PoseLandmark as L


@dataclass(frozen=True)
class StandingThresholds:
    visibility: float = 0.5
    # Standing raises the shoulders by roughly a torso length; half a shoulder width (~20 cm) is
    # well above a stretch or a lean back.
    rise_widths: float = 0.5
    head_out_rise_widths: float = 0.25
    head_top_y: float = 0.02  # nose at or above this, or not visible, means the head left the top
    baseline_alpha: float = 0.05  # EMA weight per seated frame
    # Only frames near or below the seated line teach it, so a half-rise cannot drag it upward.
    learn_band_widths: float = 0.15
    min_baseline_s: float = 2.0
    enter_s: float = 0.6
    exit_s: float = 1.0


class StandingDetector:
    def __init__(self, thresholds: StandingThresholds = StandingThresholds()) -> None:
        self.thresholds = thresholds
        self.reset(None)

    def reset(self, person_id: int | None) -> None:
        self._person = person_id
        self._base_y: float | None = None
        self._base_width = 0.0
        self._base_since: float | None = None
        self._standing = False
        self._pending_since: float | None = None

    def update(self, ts: float, person_id: int | None, pose: PersonPose | None, seated: bool) -> bool:
        t = self.thresholds
        if person_id != self._person:
            self.reset(person_id)
        raised = self._standing  # no shoulder evidence: keep the current state
        if pose is not None:
            points = pose.keypoints
            shoulders = points[[L.LEFT_SHOULDER, L.RIGHT_SHOULDER]]
            if (shoulders[:, 3] >= t.visibility).all():
                mid_y = float(shoulders[:, 1].mean())
                width = float(np.linalg.norm(shoulders[0, :2] - shoulders[1, :2]))
                ready = self._base_since is not None and ts - self._base_since >= t.min_baseline_s
                if ready and self._base_y is not None:
                    nose = points[L.NOSE]
                    head_out = nose[3] < t.visibility or float(nose[1]) <= t.head_top_y
                    rise = (self._base_y - mid_y) / max(self._base_width, 1e-6)
                    raised = rise >= (t.head_out_rise_widths if head_out else t.rise_widths)
                else:
                    raised = False
                if seated and not self._standing and not raised:
                    self._learn(ts, mid_y, width)
        if raised == self._standing:
            self._pending_since = None
        elif self._pending_since is None:
            self._pending_since = ts
        elif ts - self._pending_since >= (t.enter_s if raised else t.exit_s):
            self._standing, self._pending_since = raised, None
        return self._standing

    def _learn(self, ts: float, mid_y: float, width: float) -> None:
        if self._base_y is None:
            self._base_y, self._base_width, self._base_since = mid_y, width, ts
            return
        t = self.thresholds
        if (self._base_y - mid_y) > t.learn_band_widths * max(self._base_width, 1e-6):
            return
        a = t.baseline_alpha
        self._base_y += a * (mid_y - self._base_y)
        self._base_width += a * (width - self._base_width)
