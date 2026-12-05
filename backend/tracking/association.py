"""One-to-one assignment of observations to person boxes."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot

from backend.core.types import BBox, ObjectDetection, PersonPose
from backend.core.types import PoseLandmark as L


@dataclass(frozen=True)
class AssociationThresholds:
    min_pose_iou: float = 0.10
    min_containment: float = 0.4
    leg_visibility: float = 0.65
    standing_extension: float = 0.96
    standing_drop: float = 0.40


@dataclass(frozen=True)
class Observation:
    bbox: BBox
    track_id: int | None
    pose_index: int | None = None
    face_index: int | None = None
    standing: bool = False


def fraction_inside(subject: BBox, container: BBox) -> float:
    width = max(0.0, min(subject.x2, container.x2) - max(subject.x1, container.x1))
    height = max(0.0, min(subject.y2, container.y2) - max(subject.y1, container.y1))
    return width * height / subject.area if subject.area else 0.0


def match_boxes(
    boxes: Sequence[BBox], targets: Sequence[BBox | None], minimum: float, *, containment: bool = False
) -> dict[int, int]:
    pairs = []
    for i, box in enumerate(boxes):
        for j, target in enumerate(targets):
            if target is not None:
                score = fraction_inside(target, box) if containment else box.iou(target)
                if score >= minimum:
                    pairs.append((score, -abs(box.center[0] - target.center[0]), i, j))
    used: set[int] = set()
    matches: dict[int, int] = {}
    for _, _, i, j in sorted(pairs, reverse=True):
        if i not in matches and j not in used:
            matches[i] = j
            used.add(j)
    return matches


def _standing(pose: PersonPose, box: BBox, t: AssociationThresholds) -> bool:
    for indices in ((L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE), (L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE)):
        hip, knee, ankle = pose.keypoints[list(indices)]
        if min(hip[3], knee[3], ankle[3]) < t.leg_visibility:
            return False
        dy = float(ankle[1] - hip[1])
        if dy < box.height * t.standing_drop:
            return False
        length = hypot(*(knee[:2] - hip[:2])) + hypot(*(ankle[:2] - knee[:2]))
        if hypot(*(ankle[:2] - hip[:2])) < length * t.standing_extension:
            return False
    return True


def observations(
    detections: Sequence[ObjectDetection],
    poses: Sequence[PersonPose],
    faces: Sequence[BBox],
    limit: int,
    thresholds: AssociationThresholds = AssociationThresholds(),
    *,
    preferred_track_id: int | None = None,
) -> list[Observation]:
    selected = []
    seen: set[int] = set()
    ranked = sorted(
        detections,
        key=lambda d: (
            preferred_track_id is not None and d.track_id == preferred_track_id,
            d.confidence,
            d.bbox.area,
        ),
        reverse=True,
    )
    for item in ranked:
        if item.bbox.area <= 0 or item.track_id in seen:
            continue
        selected.append(item)
        if item.track_id is not None:
            seen.add(item.track_id)
        if len(selected) >= limit:
            break
    boxes = [item.bbox for item in selected]
    pose_map = match_boxes(boxes, [pose.bbox for pose in poses], thresholds.min_pose_iou)
    face_map = match_boxes(boxes, faces, thresholds.min_containment, containment=True)
    return [
        Observation(
            item.bbox,
            item.track_id,
            pose_map.get(index),
            face_map.get(index),
            index in pose_map and _standing(poses[pose_map[index]], item.bbox, thresholds),
        )
        for index, item in enumerate(selected)
    ]
