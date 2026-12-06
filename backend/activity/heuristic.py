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
    evidence_seconds: float = 1.25
    release_margin: float = 0.08
    yaw_away_deg: float = 23.0
    pitch_up_deg: float = 18.0
    pitch_down_away_deg: float = -32.0
    nose_desk_y: float = -0.25
    nose_desk_y_max: float = 0.2
    ear_depth_difference: float = 0.3
    desk_wrist_y: float = 0.28  # shoulder widths below shoulder midpoint
    absent: float = 0.6
    multiple: float = 0.4
    multiple_count: int = 2
    phone: float = 0.3
    # A phone seen on most of the evidence window is phone use even when no hand can be linked
    # to it (hands below the frame, or region-level evidence without a box).
    phone_sustained: float = 0.8
    ear: float = 0.5
    away: float = 0.5
    mar_std: float = 0.08
    mar_mean: float = 0.15
    reaching: float = 0.3
    book: float = 0.4
    reading_hand_span: float = 1.25  # shoulder widths, hands near the same page
    reading_hand_support: float = 0.5
    read_pitch: float = -14
    read_down: float = 0.6
    head_std_deg: float = 5
    write_pitch: float = -20
    write_down: float = 0.5
    writing_motion: float = 0.5
    wrist_min_speed: float = 0.02  # shoulder widths per second
    wrist_max_speed: float = 0.8
    idle_speed: float = 0.04
    closed: float = 0.7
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
    name = "heuristic-v3"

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
        window = [f for f in window if window[-1].timestamp - f.timestamp <= t.evidence_seconds]
        signals = [frame.signals for frame in window]
        wrist, body_speed = _motion(window, t)
        mar = [s.mar for s in signals if s.mar is not None]
        pitches = [s.head_pitch_deg for s in signals if s.head_pitch_deg is not None]
        yaws = [s.head_yaw_deg for s in signals if s.head_yaw_deg is not None]
        steady = bool(
            pitches and np.std(pitches) <= t.head_std_deg and (not yaws or np.std(yaws) <= t.head_std_deg)
        )
        phone = _fraction(
            s.phone_near_hand
            or s.phone_near_face
            or (s.phone_visible and (s.hand_near_face or s.hand_near_ear))
            for s in signals
        )
        ear = _fraction(s.hand_near_ear for s in signals)
        phone_seen = _fraction(s.phone_visible for s in signals)
        down = _fraction(s.head_pitch_deg is not None and s.head_pitch_deg < t.read_pitch for s in signals)
        writing_down = _fraction(
            (f.signals.head_pitch_deg is not None and f.signals.head_pitch_deg < t.write_pitch)
            or (
                f.signals.pose_present
                and t.nose_desk_y < f.vector[FEATURE_INDEX["pose_0_y"]] < t.nose_desk_y_max
                and min(f.vector[FEATURE_INDEX["pose_15_y"]], f.vector[FEATURE_INDEX["pose_16_y"]])
                >= t.desk_wrist_y
            )
            for f in window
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
        desk = _fraction(
            f.signals.pose_present
            and not f.signals.phone_visible
            and all(f.vector[FEATURE_INDEX[f"pose_{i}_y"]] >= t.desk_wrist_y for i in (15, 16))
            for f in window
        )
        writing = writing_down if max(desk, wrist) >= t.writing_motion and not phone else 0.0
        hands_together = _fraction(
            f.signals.pose_present
            and abs(f.vector[FEATURE_INDEX["pose_15_x"]] - f.vector[FEATURE_INDEX["pose_16_x"]])
            <= t.reading_hand_span
            for f in window
        )
        reading = (
            down if steady and hands_together >= t.reading_hand_support and writing < t.write_down else 0.0
        )

        def turned(f: FusedFeatures) -> bool:
            # In profile the nose projects outside the ears, with one ear clearly farther from the camera.
            v = f.vector
            left, right = v[FEATURE_INDEX["pose_7_x"]], v[FEATURE_INDEX["pose_8_x"]]
            nose = v[FEATURE_INDEX["pose_0_x"]]
            return bool(
                f.signals.pose_present
                and v[FEATURE_INDEX["pose_0_y"]] <= 0
                and not min(left, right) <= nose <= max(left, right)
                and abs(v[FEATURE_INDEX["pose_7_z"]] - v[FEATURE_INDEX["pose_8_z"]]) > t.ear_depth_difference
            )

        away = _fraction(
            turned(f)
            or abs(s.head_yaw_deg or 0.0) >= t.yaw_away_deg
            or (s.head_pitch_deg or 0.0) >= t.pitch_up_deg
            or (
                (s.gaze_off_screen or (s.head_pitch_deg or 0.0) < t.pitch_down_away_deg)
                and book < t.book
                and writing < t.write_down
            )
            for f, s in zip(window, signals, strict=True)
        )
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
            # Phone use needs a phone seen in the window: a hand at the ear alone is not a call,
            # and region-only phone evidence (no box near a hand) loses to a writing pattern.
            (Label.PHONE_USE, ear if phone_seen > 0 else 0.0, t.ear),
            (Label.PHONE_USE, phone_seen if writing < t.write_down else 0.0, t.phone_sustained),
            (Label.LOOKING_AWAY, away, t.away),
            (Label.TALKING, talking, 0.0),
            (Label.REACHING, _fraction(s.reaching for s in signals), t.reaching),
            (Label.READING, book, t.book),
            (Label.READING, reading, t.read_down),
            (Label.WRITING, writing, t.write_down),
            (Label.IDLE, closed, t.closed),
            (Label.IDLE, idle, t.slouching),
        ]
        scores = dict.fromkeys(Label, 0.0)
        winner = None
        for label, support, cutoff in rows:
            scores[label] = max(scores[label], support)
            required = cutoff - (t.release_margin if label == self._previous else 0)
            if winner is None and support > 0 and support >= required:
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
