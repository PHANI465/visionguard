from collections import deque
from dataclasses import dataclass
from math import asin, atan2, degrees, hypot

import numpy as np

from backend.config import Settings
from backend.core.types import FloatArray, GazeResult, PersonPose, PoseLandmark
from backend.gaze.face import Face, Faces
from backend.pose.features import THRESHOLDS as POSE


@dataclass(frozen=True)
class GazeThresholds:
    iris_degrees: float = 25.0
    cell_yaw: float = 12.0
    cell_pitch: float = 10.0
    off_yaw: float = 30.0
    off_down: float = -25.0
    off_up: float = 20.0
    frontal_yaw: float = 15.0
    frontal_pitch: float = 12.0
    min_calibration_samples: int = 5
    absolute_yaw: float = 30.0
    absolute_pitch: float = 25.0
    # Approximate nose protrusion and neutral nose drop in units of ear-to-ear width.
    nose_depth_ratio: float = 0.55
    neutral_nose_drop: float = 0.12
    closed_ear: float = 0.2
    blink: float = 0.5
    stability_window: int = 10
    stability_degrees: float = 15.0


def head_angles(matrix: FloatArray) -> tuple[float, float, float]:
    """Camera x-right, y-up, z toward viewer. R = Rz(-roll) Ry(yaw) Rx(-pitch).

    Normalize columns to remove uniform scale. At gimbal lock choose roll zero.
    """
    rotation = matrix[:3, :3]
    rotation = rotation / np.maximum(np.linalg.norm(rotation, axis=0), np.finfo(np.float32).eps)
    yaw = asin(float(np.clip(-rotation[2, 0], -1, 1)))
    if hypot(rotation[0, 0], rotation[1, 0]) <= np.finfo(np.float32).eps:
        pitch, roll = atan2(rotation[1, 2], rotation[1, 1]), 0.0
    else:
        pitch = -atan2(rotation[2, 1], rotation[2, 2])
        roll = -atan2(rotation[1, 0], rotation[0, 0])
    return degrees(yaw), degrees(pitch), degrees(roll)


def eye_mouth_ratios(xy: FloatArray) -> tuple[float, float]:
    """Use pixel-space distances to preserve aspect ratio on rectangular frames."""

    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(xy[a] - xy[b]))

    def ratio(heights: tuple[tuple[int, int], ...], a: int, b: int) -> float:
        width = dist(a, b)
        return sum(dist(i, j) for i, j in heights) / (len(heights) * width) if width else 0.0

    left = ratio(((160, 144), (158, 153)), 33, 133)
    right = ratio(((385, 380), (387, 373)), 362, 263)
    mouth = ratio(((13, 14), (82, 87), (312, 317)), 78, 308)
    return (left + right) / 2, mouth


def iris_offset(xy: FloatArray) -> tuple[float, float]:
    """Average iris centers and rim centroids; positive y denotes looking up."""

    def axis(value: float, a: float, b: float) -> float:
        return float(np.clip((2 * value - a - b) / abs(a - b), -1, 1)) if a != b else 0.0

    dx = dy = 0.0
    for first, a, b, top, bottom in ((468, 33, 133, 159, 145), (473, 362, 263, 386, 374)):
        x, y = (xy[first] + xy[first + 1 : first + 5].mean(axis=0)) / 2
        dx += axis(x, xy[a, 0], xy[b, 0])
        dy -= axis(y, xy[top, 1], xy[bottom, 1])
    return dx / 2, dy / 2


def primary_face(faces: list[Face], person: PersonPose | None) -> Face:
    if person is not None:
        head = person.keypoints[[PoseLandmark.NOSE, PoseLandmark.LEFT_EAR, PoseLandmark.RIGHT_EAR]]
        anchors = head[head[:, 3] >= POSE.visibility, :2]
        if len(anchors):
            candidates = []
            for i, face in enumerate(faces):
                box = face.bbox
                inside = (anchors >= (box.x1, box.y1)) & (anchors <= (box.x2, box.y2))
                hits = int(inside.all(axis=1).sum())
                if hits:
                    distance = float(np.linalg.norm(anchors.mean(axis=0) - box.center))
                    candidates.append((hits, -distance, i))
            if candidates:
                return faces[max(candidates)[2]]
    return max(faces, key=lambda f: f.bbox.area)


class GazeEstimator:
    def __init__(self, settings: Settings, thresholds: GazeThresholds = GazeThresholds()) -> None:
        self.thresholds = thresholds
        self._window = settings.baseline_window_seconds
        self._calibration: list[tuple[float, float]] = []
        self._baseline = np.zeros(2)
        self._elapsed = 0.0
        self._previous_ts: float | None = None
        self._recent: deque[tuple[float, float]] = deque(maxlen=thresholds.stability_window)

    def mark_absent(self) -> None:
        self._previous_ts = None
        self._recent.clear()

    def _pose_gaze(self, faces: Faces, sequence: int, person: PersonPose | None) -> GazeResult:
        result = GazeResult(sequence, False)
        if person is None:
            return result
        head = person.keypoints[[PoseLandmark.NOSE, PoseLandmark.LEFT_EAR, PoseLandmark.RIGHT_EAR]]
        if np.min(head[:, 3]) < POSE.visibility:
            return result
        nose, left, right = head[:, :2] * (faces.width, faces.height)
        span = float(np.linalg.norm(left - right))
        if span < 1:
            return result
        x, y = (nose - (left + right) / 2) / span
        t = self.thresholds
        yaw = degrees(atan2(x, t.nose_depth_ratio))
        pitch = degrees(atan2(t.neutral_nose_drop - y, t.nose_depth_ratio))
        result.off_screen = abs(yaw) > t.absolute_yaw or not t.off_down <= pitch <= t.off_up
        return result

    def update(self, face_result: Faces, sequence: int, person: PersonPose | None = None) -> GazeResult:
        if not face_result.faces:
            self.mark_absent()
            return self._pose_gaze(face_result, sequence, person)
        face = primary_face(face_result.faces, person)
        xy = face.landmarks[:, :2] * np.array([face_result.width, face_result.height], dtype=np.float32)
        yaw, pitch, roll = head_angles(face.matrix)
        dx, dy = iris_offset(xy)
        ear, mar = eye_mouth_ratios(xy)
        t = self.thresholds
        angles = (yaw + t.iris_degrees * dx, pitch + t.iris_degrees * dy)
        ts = face_result.timestamp
        frontal = abs(yaw) <= t.frontal_yaw and abs(pitch) <= t.frontal_pitch
        if frontal and self._elapsed < self._window:
            if self._previous_ts is not None:
                self._elapsed += max(0.0, ts - self._previous_ts)
            self._calibration.append(angles)
            if len(self._calibration) >= t.min_calibration_samples:
                self._baseline = np.median(self._calibration, axis=0)
        self._previous_ts = ts if frontal else None
        rel_yaw, rel_pitch = angles - self._baseline
        col = 2 if rel_yaw > t.cell_yaw else int(rel_yaw >= -t.cell_yaw)
        row = 2 if rel_pitch < -t.cell_pitch else int(rel_pitch <= t.cell_pitch)
        off_screen = bool(
            abs(yaw) > t.absolute_yaw
            or abs(pitch) > t.absolute_pitch
            or abs(rel_yaw) > t.off_yaw
            or not t.off_down <= rel_pitch <= t.off_up
        )
        self._recent.append(angles)
        deviation = np.std(self._recent, axis=0).mean()
        stability = 1 - float(np.clip(deviation / t.stability_degrees, 0, 1))
        return GazeResult(
            sequence,
            True,
            len(face_result.faces),
            face.bbox,
            yaw,
            pitch,
            roll,
            (dx, dy),
            row * 3 + col,
            off_screen,
            stability,
            ear,
            mar,
            ear < t.closed_ear or face.blink > t.blink,
            face.landmarks,
            [f.bbox for f in face_result.faces],
        )
