"""Frame-time smoothing, severity hysteresis and event suppression."""

from dataclasses import dataclass

from backend.anomaly.baseline import GaussianBaseline
from backend.anomaly.rules import RuleEngine
from backend.config import Settings
from backend.core.protocols import AnomalyScorer
from backend.core.rules import RuleProfile
from backend.core.types import (
    ActivityPrediction,
    AnomalyResult,
    FusedFeatures,
    Posture,
    PresenceState,
    SeverityLevel,
)


@dataclass(frozen=True)
class ScoringThresholds:
    release_margin: float = 0.05
    nominal_fps: float = 5.0
    deviation_low_band_fraction: float = 0.5


_LEVELS = tuple(SeverityLevel)


class HybridAnomalyScorer:
    def __init__(self, profile: RuleProfile, nominal_fps: float = ScoringThresholds.nominal_fps) -> None:
        if nominal_fps <= 0:
            raise ValueError("nominal_fps must be positive")
        self.profile = profile
        self.nominal_fps = nominal_fps
        self.reset()

    def reset(self) -> None:
        self.engine = RuleEngine(self.profile)
        self.baseline = (
            GaussianBaseline(self.profile.baseline_window_s) if self.profile.baseline_enabled else None
        )
        self._last_ts: float | None = None
        self._score = 0.0
        self._rank = 0
        self._fired: dict[int, float] = {}

    @property
    def calibration_failure(self) -> str | None:
        return self.baseline.reason if self.baseline else None

    def update(self, features: FusedFeatures, activity: ActivityPrediction | None) -> AnomalyResult:
        ts = features.timestamp
        evaluated = self.engine.update(features.signals, activity.label if activity else None, ts)
        signals = features.signals
        # While the camera is out of place the frames say nothing about the person: the
        # baseline neither learns from nor scores them (the camera_moved rule logs the pause).
        deviation = (
            self.baseline.update(features, bool(evaluated.active))
            if self.baseline is not None and not signals.camera_moved
            else 0.0
        )
        # Standing and leaving the seat are labelled states with their own rules. The seated
        # baseline would read every one of them as unusual behaviour (live test d919b657).
        if signals.presence == PresenceState.AWAY or signals.posture == Posture.STANDING:
            deviation = 0.0
        levels = self.profile.thresholds
        # Calibrated distance alone can support a low alert. Higher levels require rule evidence.
        cap = levels.low + ScoringThresholds.deviation_low_band_fraction * (levels.medium - levels.low)
        raw = max(evaluated.score, min(deviation, cap)) if self.profile.severity_enabled else 0.0
        ticks = 1.0 if self._last_ts is None else max(0.0, (ts - self._last_ts) * self.nominal_fps)
        alpha = 1 - (1 - self.profile.ema_alpha) ** ticks
        self._score += alpha * (raw - self._score)
        self._last_ts = ts
        previous = self._rank
        self._rank = 0
        for rank, threshold in enumerate((levels.low, levels.medium, levels.high), 1):
            boundary = threshold - (ScoringThresholds.release_margin if rank <= previous else 0.0)
            if self.profile.severity_enabled and self._score > 0 and self._score >= boundary:
                self._rank = rank
        escalation = self._rank > previous > 0
        eligible = self._rank > previous or bool(evaluated.newly_active)
        last = self._fired.get(self._rank)
        cooled = last is None or ts - last >= self.profile.event_cooldown_s
        event = self.profile.alerts_enabled and self._rank > 0 and eligible and (escalation or cooled)
        if event:
            self._fired[self._rank] = ts
        return AnomalyResult(
            ts,
            self._score,
            raw,
            evaluated.score,
            deviation,
            _LEVELS[self._rank],
            evaluated.active,
            evaluated.newly_active,
            event,
            self.baseline is None or self.baseline.ready,
            self.baseline.progress if self.baseline else 1.0,
        )


def build_scorer(profile: RuleProfile, settings: Settings) -> AnomalyScorer:
    return HybridAnomalyScorer(profile, settings.target_fps)
