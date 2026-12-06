"""Minimum-dwell label smoothing for the deployed activity classifier.

The live test d919b657 showed 140 label segments in 519 s, most of them 1-2 predictions long,
cycling focused_work / phone_use / looking_away. A new label is shown only after the raw
classifier has predicted it continuously for ``min_dwell_s`` of frame time; until then the
current label stays. Alternating raw labels never switch.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from backend.core.protocols import ActivityClassifier
from backend.core.types import ActivityLabel, ActivityPrediction, FusedFeatures


@dataclass(frozen=True)
class DwellThresholds:
    # At the default 1 s stride, 2.5 s needs four consecutive predictions, so a run of three
    # or fewer (the 1-3 s flicker) never shows. Frame-timestamp jitter cannot shorten it.
    min_dwell_s: float = 2.5


class DwellSmoother:
    def __init__(self, inner: ActivityClassifier, thresholds: DwellThresholds = DwellThresholds()) -> None:
        self.inner = inner
        self.name = inner.name
        self.window_size = inner.window_size
        self.stride = inner.stride
        self.thresholds = thresholds
        self._shown: ActivityLabel | None = None
        self._candidate: ActivityLabel | None = None
        self._since = 0.0

    def predict(self, window: Sequence[FusedFeatures]) -> ActivityPrediction:
        raw = self.inner.predict(window)
        now = raw.window_end_ts
        previous = self._shown
        shown = raw.label if previous is None else previous
        if raw.label == shown:
            self._candidate = None
        else:
            if raw.label != self._candidate:
                self._candidate, self._since = raw.label, now
            if now - self._since >= self.thresholds.min_dwell_s:
                shown, self._candidate = raw.label, None
        self._shown = shown
        changed = previous is not None and shown != previous
        if shown == raw.label:
            return replace(raw, changed=changed)
        return replace(raw, label=shown, confidence=raw.probabilities.get(shown, 0.0), changed=changed)
