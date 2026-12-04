import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import fmean

import numpy as np

from backend.core.features import FEATURE_INDEX, POSE_SLICE
from backend.core.types import ActivityLabel as Label
from backend.core.types import ActivityPrediction, FusedFeatures, Posture


@dataclass(frozen=True)
class HeuristicThresholds:
    absent: float = 0.6
    multiple: float = 0.4
    multiple_count: int = 2
    phone: float = 0.3
    ear: float = 0.5
    away: float = 0.5
    mar_std: float = 0.08
    mar_mean: float = 0.15
    reaching: float = 0.3
    book: float = 0.4
    read_pitch: float = -15
    read_down: float = 0.6
    head_std_deg: float = 5
    write_pitch: float = -20
    write_down: float = 0.5
    writing_motion: float = 0.5
    wrist_min_speed: float = 0.02  # shoulder widths per second
    wrist_max_speed: float = 0.8
    idle_speed: float = 0.04
    closed: float = 0.4
    gaze_stability: float = 0.4
    slouching: float = 0.5


def _fraction(values: Iterable[bool]) -> float:
    return fmean(values)


def _motion(window: Sequence[FusedFeatures], limits: HeuristicThresholds) -> tuple[float, float]:
    """Fraction of consecutive intervals with writing motion, mean landmark speed."""
    writing = 0
    speeds = []
    for before, after in itertools.pairwise(window):
        dt = after.timestamp - before.timestamp
        if dt <= 0 or not (before.signals.pose_present and after.signals.pose_present):
            continue
        velocity = (after.vector[POSE_SLICE] - before.vector[POSE_SLICE]).reshape(-1, 3) / dt
        speeds.append(float(np.linalg.norm(velocity, axis=1).mean()))
        for wrist, shoulder in ((15, 11), (16, 12)):
            speed = np.linalg.norm(velocity[wrist, :2])
            below = (
                after.vector[FEATURE_INDEX[f"pose_{wrist}_y"]]
                > after.vector[FEATURE_INDEX[f"pose_{shoulder}_y"]]
            )
            if below and limits.wrist_min_speed <= speed <= limits.wrist_max_speed:
                writing += 1
                break
    return writing / max(1, len(window) - 1), fmean(speeds) if speeds else float("inf")


class HeuristicActivityClassifier:
    name = "heuristic-v1"

    def __init__(
        self, window_size: int = 30, stride: int = 5, thresholds: HeuristicThresholds = HeuristicThresholds()
    ) -> None:
        if min(window_size, stride) < 1:
            raise ValueError("Window and stride must be positive")
        self.window_size = window_size
        self.stride = stride
        self.thresholds = thresholds
        self._previous: Label | None = None

    def predict(self, window: Sequence[FusedFeatures]) -> ActivityPrediction:
        if not window:
            raise ValueError("Activity prediction requires at least one frame")
        t = self.thresholds
        signals = [frame.signals for frame in window]
        wrist, body_speed = _motion(window, t)
        mar = [s.mar for s in signals if s.mar is not None]
        pitches = [s.head_pitch_deg for s in signals if s.head_pitch_deg is not None]
        yaws = [s.head_yaw_deg for s in signals if s.head_yaw_deg is not None]
        steady = bool(
            pitches and np.std(pitches) <= t.head_std_deg and (not yaws or np.std(yaws) <= t.head_std_deg)
        )
        phone = _fraction(s.phone_visible and (s.phone_near_face or s.phone_near_hand) for s in signals)
        ear = _fraction(s.hand_near_ear for s in signals)
        down = _fraction(s.head_pitch_deg is not None and s.head_pitch_deg < t.read_pitch for s in signals)
        writing_down = _fraction(
            s.head_pitch_deg is not None and s.head_pitch_deg < t.write_pitch for s in signals
        )
        book = _fraction(s.book_visible for s in signals)
        closed = _fraction(s.eyes_closed for s in signals)
        slouch = _fraction(
            s.posture == Posture.SLOUCHING
            and s.gaze_stability is not None
            and s.gaze_stability < t.gaze_stability
            for s in signals
        )
        talking = (
            len(mar) / len(window) if mar and np.std(mar) > t.mar_std and fmean(mar) > t.mar_mean else 0.0
        )
        reading = down if steady and wrist < t.writing_motion else 0.0
        idle = slouch if body_speed < t.idle_speed else 0.0
        # Each row is a separate sufficient condition, ordered by label priority.
        rows = [
            (Label.ABSENT, _fraction(not s.pose_present and not s.face_present for s in signals), t.absent),
            (
                Label.MULTIPLE_PEOPLE,
                _fraction(max(s.person_count, s.face_count) >= t.multiple_count for s in signals),
                t.multiple,
            ),
            (Label.PHONE_USE, phone, t.phone),
            (Label.PHONE_USE, ear, t.ear),
            (Label.LOOKING_AWAY, _fraction(s.gaze_off_screen for s in signals), t.away),
            (Label.TALKING, talking, 0.0),
            (Label.REACHING, _fraction(s.reaching for s in signals), t.reaching),
            (Label.READING, book, t.book),
            (Label.READING, reading, t.read_down),
            (Label.WRITING, writing_down if wrist >= t.writing_motion else 0.0, t.write_down),
            (Label.IDLE, closed, t.closed),
            (Label.IDLE, idle, t.slouching),
        ]
        scores = dict.fromkeys(Label, 0.0)
        winner = None
        for label, support, cutoff in rows:
            scores[label] = max(scores[label], support)
            if winner is None and support > 0 and support >= cutoff:
                winner = (label, support)
        scores[Label.FOCUSED_WORK] = 1 - max(scores.values())
        label, support = winner or (Label.FOCUSED_WORK, scores[Label.FOCUSED_WORK])
        total = sum(scores.values())
        changed = self._previous is not None and self._previous != label
        self._previous = label
        return ActivityPrediction(
            label,
            (1 + support) / 2,
            {k: v / total for k, v in scores.items()},
            window[0].timestamp,
            window[-1].timestamp,
            self.name,
            changed,
        )
