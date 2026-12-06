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
    ObjectsResult,
    PoseResult,
    Signals,
)
from backend.core.types import PoseLandmark as L
from backend.objects.region import RegionObjects
from backend.pose.features import THRESHOLDS as POSE


@dataclass(frozen=True)
class FusionThresholds:
    phone_padding: float = 0.25
    phone_face_heights: float = 1.0
    mouth_open: float = 0.5
    # A screen narrower than this fraction of the frame is far behind the subject (room
    # furniture, ~3 m away). A readable second screen or laptop near the desk spans more.
    min_screen_width: float = 0.2


def _near_face(phone: BBox, face: BBox, t: FusionThresholds) -> bool:
    dx = max(0.0, phone.x1 - face.x2, face.x1 - phone.x2)
    dy = max(0.0, phone.y1 - face.y2, face.y1 - phone.y2)
    return face.height > 0 and hypot(dx, dy) <= face.height * t.phone_face_heights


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
    count = max(objects.person_count, gaze.face_count, len(pose.persons))
    signals = Signals(
        person_count=count,
        pose_present=count > 0 if primary_visible is None else primary_visible,
        face_present=gaze.face_detected,
        face_count=gaze.face_count,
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
