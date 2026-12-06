from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot

import numpy as np

from backend.config import get_settings
from backend.core.features import FEATURE_DIM, FEATURE_INDEX, POSE_SLICE
from backend.core.types import (
    BBox,
    Frame,
    FusedFeatures,
    GazeResult,
    ObjectClass,
    ObjectDetection,
    ObjectsResult,
    PersonPose,
    PoseResult,
    PresenceState,
    Signals,
)
from backend.core.types import PoseLandmark as L
from backend.objects.region import RegionObjects
from backend.pose.features import THRESHOLDS as POSE
from backend.tracking.association import Observation, fraction_inside


@dataclass(frozen=True)
class FusionThresholds:
    phone_padding: float = 0.25
    phone_face_heights: float = 1.0
    mouth_open: float = 0.5
    # A screen narrower than this fraction of the frame is far behind the subject (room
    # furniture, ~3 m away). A readable second screen or laptop near the desk spans more.
    min_screen_width: float = 0.2
    # People are bodies (a pose with both shoulders) plus person boxes that are not a body
    # already counted. A box-only person must be confident, tall, and mostly outside the first
    # body: a page held up by the subject (live test d919b657) sits inside their box. The
    # visitor in second_person.mp4 has no pose; their box is 0.85-0.96 confident, 0.5-1.0
    # tall and 42% inside the subject's.
    body_match_iou: float = 0.3
    body_match_containment: float = 0.6
    extra_box_confidence: float = 0.6
    extra_box_height: float = 0.4
    extra_box_inside_subject: float = 0.8


def _near_face(phone: BBox, face: BBox, t: FusionThresholds) -> bool:
    dx = max(0.0, phone.x1 - face.x2, face.x1 - phone.x2)
    dy = max(0.0, phone.y1 - face.y2, face.y1 - phone.y2)
    return face.height > 0 and hypot(dx, dy) <= face.height * t.phone_face_heights


def _body_box(person: PersonPose) -> BBox | None:
    """The pose's box when both shoulders are visible, else None (not a body)."""
    shoulders = person.keypoints[[L.LEFT_SHOULDER, L.RIGHT_SHOULDER]]
    width = float(np.linalg.norm(shoulders[0, :2] - shoulders[1, :2]))
    if not (shoulders[:, 3] >= POSE.visibility).all() or width < POSE.min_width:
        return None
    if person.bbox is not None:
        return person.bbox
    visible = person.keypoints[person.keypoints[:, 3] >= POSE.visibility, :2]
    (x1, y1), (x2, y2) = visible.min(axis=0), visible.max(axis=0)
    return BBox(float(x1), float(y1), float(x2), float(y2))


def plausible_extra(confidence: float, box: BBox, first: BBox, t: FusionThresholds) -> bool:
    """A box-only person beside the first person, not something the first person holds up."""
    return (
        confidence >= t.extra_box_confidence
        and box.height >= t.extra_box_height
        and fraction_inside(box, first) < t.extra_box_inside_subject
    )


def count_people(pose: PoseResult, objects: ObjectsResult, t: FusionThresholds) -> int:
    """Bodies, then person boxes that are plausibly another person (see FusionThresholds)."""
    counted = [box for box in map(_body_box, pose.persons) if box is not None]
    for item in sorted(objects.persons, key=lambda person: -person.confidence):
        box = item.bbox
        if any(
            box.iou(other) >= t.body_match_iou or fraction_inside(other, box) >= t.body_match_containment
            for other in counted
        ):
            continue
        if not counted or plausible_extra(item.confidence, box, counted[0], t):
            counted.append(box)
    return len(counted)


def plausible_observations(
    candidates: Sequence[Observation],
    detections: Sequence[ObjectDetection],
    poses: Sequence[PersonPose],
    t: FusionThresholds = FusionThresholds(),
) -> list[Observation]:
    """Tracker input with the same people rule as person_count (live test: a page became P2).

    The first observation is the subject's (association ranks the preferred track first) and
    always stays. Later ones stay with a body pose, or as a plausible box-only extra person.
    """
    confidence = {item.bbox: item.confidence for item in detections}
    kept: list[Observation] = []
    for item in candidates:
        body = item.pose_index is not None and _body_box(poses[item.pose_index]) is not None
        if not kept or body or plausible_extra(confidence.get(item.bbox, 0.0), item.bbox, kept[0].bbox, t):
            kept.append(item)
    return kept


def fuse(
    pose: PoseResult,
    gaze: GazeResult,
    objects: ObjectsResult,
    frame: Frame,
    *,
    confidence: float | None = None,
    thresholds: FusionThresholds = FusionThresholds(),
    primary_visible: bool | None = None,
    primary_objects: set[int] | None = None,
    regional_labels: set[ObjectClass] | None = None,
) -> FusedFeatures:
    if confidence is None:
        confidence = get_settings().object_confidence
    v = np.zeros(FEATURE_DIM, np.float32)
    phones = []
    scores: dict[ObjectClass, float] = {}
    if isinstance(objects, RegionObjects):
        scores.update(
            (label, score)
            for label, score in objects.visible_scores.items()
            if regional_labels is None or label in regional_labels
        )
    for index, obj in enumerate(objects.detections):
        if (
            primary_objects is not None
            and obj.label in (ObjectClass.PHONE, ObjectClass.BOOK)
            and index not in primary_objects
        ):
            continue
        if obj.label == ObjectClass.SECOND_SCREEN and obj.bbox.width < thresholds.min_screen_width:
            continue
        scores[obj.label] = max(scores.get(obj.label, 0.0), obj.confidence)
        if obj.label == ObjectClass.PHONE and obj.confidence >= confidence:
            phones.append(obj.bbox)
    visible = {label for label, score in scores.items() if score >= confidence}
    if not (gaze.face_detected or objects.person_count):
        pose = PoseResult(frame.sequence, [], None)
    near_hand = False
    has_pose = bool(pose.persons) and (primary_visible is None or pose.primary_features is not None)
    if has_pose:
        kp = pose.persons[0].keypoints
        shoulders = kp[[L.LEFT_SHOULDER, L.RIGHT_SHOULDER], :2]
        width = float(np.linalg.norm(shoulders[0] - shoulders[1]))
        if width >= POSE.min_width:
            centered = kp[:, :3].copy()
            centered[:, :2] -= shoulders.mean(axis=0)
            v[POSE_SLICE] = (centered / width).ravel()
        hands = kp[[L.LEFT_WRIST, L.RIGHT_WRIST, L.LEFT_INDEX, L.RIGHT_INDEX, L.LEFT_THUMB, L.RIGHT_THUMB]]
        xy = hands[hands[:, 3] >= POSE.visibility, :2]
        for box in phones:
            dx, dy = box.width * thresholds.phone_padding, box.height * thresholds.phone_padding
            inside = (xy >= (box.x1 - dx, box.y1 - dy)) & (xy <= (box.x2 + dx, box.y2 + dy))
            near_hand |= bool(inside.all(axis=1).any())
    f = pose.primary_features
    # A face alone (a handwritten page in live test d919b657 raised one) shows that someone is
    # there, never a second someone: faces cannot outnumber people. Snapshot blurring keeps
    # the raw gaze.face_count.
    anyone = bool(objects.person_count or gaze.face_count or pose.persons)
    count = max(count_people(pose, objects, thresholds), int(anyone))
    pose_present = count > 0 if primary_visible is None else primary_visible
    signals = Signals(
        person_count=count,
        pose_present=pose_present,
        face_present=gaze.face_detected,
        face_count=min(gaze.face_count, count),
        head_yaw_deg=gaze.yaw_deg,
        head_pitch_deg=gaze.pitch_deg,
        head_roll_deg=gaze.roll_deg,
        gaze_region=gaze.gaze_region,
        gaze_off_screen=count > 0 and gaze.off_screen,
        gaze_stability=gaze.stability,
        eyes_closed=gaze.eyes_closed,
        ear=gaze.ear,
        mar=gaze.mar,
        mouth_open=(gaze.mar or 0.0) > thresholds.mouth_open,
        hand_near_face=bool(f and f.hand_near_face),
        hand_near_ear=bool(f and f.hand_near_ear),
        reaching=bool(f and f.reaching),
        phone_visible=ObjectClass.PHONE in visible,
        phone_near_hand=near_hand,
        phone_near_face=bool(
            gaze.face_bbox and any(_near_face(p, gaze.face_bbox, thresholds) for p in phones)
        ),
        book_visible=ObjectClass.BOOK in visible,
        cheat_sheet_visible=ObjectClass.CHEAT_SHEET in visible,
        second_screen_visible=ObjectClass.SECOND_SCREEN in visible,
        earbuds_visible=ObjectClass.EARBUDS in visible,
        unauthorized_device_visible=ObjectClass.UNAUTHORIZED_DEVICE in visible,
        presence=(
            PresenceState.PRESENT if pose_present or gaze.face_detected else PresenceState.ABSENT
        ).value,
    )
    if f:
        signals.posture = f.posture.value
    v[FEATURE_INDEX["pose_present"]] = has_pose
    v[FEATURE_INDEX["face_present"]] = gaze.face_detected
    for name, angle in (
        ("head_yaw", gaze.yaw_deg),
        ("head_pitch", gaze.pitch_deg),
        ("head_roll", gaze.roll_deg),
    ):
        v[FEATURE_INDEX[name]] = np.clip((angle or 0) / 90, -1, 1)
    v[FEATURE_INDEX["iris_dx"]], v[FEATURE_INDEX["iris_dy"]] = gaze.iris_offset or (0, 0)
    v[FEATURE_INDEX["ear"]] = gaze.ear or 0.0
    v[FEATURE_INDEX["mar"]] = gaze.mar or 0.0
    for label in (
        ObjectClass.PHONE,
        ObjectClass.BOOK,
        ObjectClass.CHEAT_SHEET,
        ObjectClass.SECOND_SCREEN,
        ObjectClass.EARBUDS,
    ):
        v[FEATURE_INDEX[f"obj_{label.value}"]] = scores.get(label, 0.0)
    v[FEATURE_INDEX["extra_persons"]] = min(max(0, count - 1), 3) / 3
    return FusedFeatures(
        frame.sequence,
        frame.timestamp,
        frame.source_id,
        v,
        signals,
        pose,
        gaze,
        objects,
        (frame.width, frame.height),
    )
