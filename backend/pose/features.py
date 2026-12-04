from dataclasses import dataclass
from math import atan2, degrees, hypot, inf

import numpy as np

from backend.core.types import PersonPose, PoseFeatures, Posture
from backend.core.types import PoseLandmark as L


@dataclass(frozen=True)
class PoseThresholds:
    visibility: float = 0.5
    duplicate_head_widths: float = 0.5
    bbox_padding: float = 0.1
    near_face: float = 0.8
    near_ear: float = 0.6
    extended: float = 0.85
    outside_span: float = 0.5
    turning: float = 0.35
    slouch_angle: float = 20.0
    nose_height: float = 0.35
    min_width: float = 1e-6


THRESHOLDS = PoseThresholds()


def compute_pose_features(person: PersonPose, thresholds: PoseThresholds = THRESHOLDS) -> PoseFeatures:
    kp = person.keypoints
    visible = kp[:, 3] >= thresholds.visibility
    xy = kp[:, :2]

    def distance(a: L, b: L) -> float:
        return float(np.linalg.norm(xy[a] - xy[b])) if visible[a] and visible[b] else inf

    left, right = L.LEFT_SHOULDER, L.RIGHT_SHOULDER
    width = distance(left, right)
    if not np.isfinite(width) or width < thresholds.min_width:
        return PoseFeatures(0, 0, 0, inf, inf, 0, 0, Posture.UNKNOWN, False, False, False)

    dx, dy = xy[right] - xy[left]
    # Order shoulder endpoints by image x so a level frontal subject reads zero.
    angle = degrees(atan2(dy if dx >= 0 else -dy, abs(dx)))
    mid = (xy[left] + xy[right]) / 2
    lean = 0.0
    if visible[L.LEFT_HIP] and visible[L.RIGHT_HIP]:
        dx, dy = (xy[L.LEFT_HIP] + xy[L.RIGHT_HIP]) / 2 - mid
        lean = degrees(atan2(abs(dx), dy))
    elif visible[L.NOSE]:
        dx, dy = mid - xy[L.NOSE]
        lean = degrees(atan2(abs(dx), dy))
    yaw = float(np.clip((kp[left, 2] - kp[right, 2]) / width, -1, 1))
    low_nose = visible[L.NOSE] and (mid[1] - xy[L.NOSE, 1]) / width < thresholds.nose_height
    posture = Posture.UPRIGHT
    if abs(yaw) > thresholds.turning:
        posture = Posture.TURNING
    elif lean > thresholds.slouch_angle or low_nose:
        posture = Posture.SLOUCHING

    wrist_distances = []
    extensions = []
    near_face = near_ear = reaching = False
    for shoulder, elbow, wrist, index, ear in (
        (left, L.LEFT_ELBOW, L.LEFT_WRIST, L.LEFT_INDEX, L.LEFT_EAR),
        (right, L.RIGHT_ELBOW, L.RIGHT_WRIST, L.RIGHT_INDEX, L.RIGHT_EAR),
    ):
        wrist_dist = distance(wrist, L.NOSE) / width
        wrist_distances.append(wrist_dist)
        near_face |= min(wrist_dist, distance(index, L.NOSE) / width) < thresholds.near_face
        near_ear |= distance(wrist, ear) / width < thresholds.near_ear and xy[wrist, 1] < xy[shoulder, 1]
        arm = distance(shoulder, elbow) + distance(elbow, wrist)
        extension = distance(shoulder, wrist) / arm if np.isfinite(arm) and arm > 0 else 0.0
        extensions.append(min(1.0, extension))
        wrist_x = xy[wrist, 0]
        outside = max(min(xy[left, 0], xy[right, 0]) - wrist_x, wrist_x - max(xy[left, 0], xy[right, 0]))
        reaching |= extension > thresholds.extended and outside / width > thresholds.outside_span
    return PoseFeatures(
        angle,
        lean,
        yaw,
        wrist_distances[0],
        wrist_distances[1],
        extensions[0],
        extensions[1],
        posture,
        bool(near_face),
        bool(near_ear),
        bool(reaching),
    )


def primary_score(person: PersonPose) -> float:
    box = person.bbox
    if box is None:
        return 0.0
    x, y = box.center
    return box.area * (1 - hypot(x - 0.5, y - 0.5))
