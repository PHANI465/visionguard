"""Hands in fusion (W4 P3): whose hands they are, the phone veto, and the hand signals.

* A hand belongs to the primary when it lies inside the primary's box and, if the pose placed
  both wrists, near one of them.
* An open hand (three or more straight fingers) cannot be gripping a phone. A phone box mostly
  inside one is a hand misread as a phone (live re-test: a raised hand flicking its fingers was
  called a phone), unless the detector is sure. The same raised open hands also void the
  subject-region phone score for the frame.
* hands_hidden_down: the head is down and neither hand is in view. It only counts once the
  primary's hands have been seen this session, so a camera that never shows the hands does not
  flag every look down. The start-of-session framing check asks for the hands in view.
* ear_grip: a curled hand held up at an ear, reaching ear height: a phone held edge-on (invisible
  to the detector) or an earpiece being touched. A chin or cheek rest stays below the ear.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import hypot

from backend.core.types import (
    BBox,
    FloatArray,
    FusedFeatures,
    HandGesture,
    HandObservation,
    ObjectClass,
    ObjectDetection,
    ObjectsResult,
    PersonPose,
)
from backend.core.types import PoseLandmark as L
from backend.hands.motion import HandMotion
from backend.perception.glances import GlanceThresholds
from backend.tracking.association import fraction_inside

_NOT_A_GRIP = frozenset(
    (HandGesture.OPEN_PALM, HandGesture.POINT, HandGesture.PEACE, HandGesture.MIDDLE_FINGER)
)
# The most telling gesture wins the hand_gesture signal.
_GESTURE_ORDER = (
    HandGesture.MIDDLE_FINGER,
    HandGesture.POINT,
    HandGesture.PEACE,
    HandGesture.THUMB,
    HandGesture.OPEN_PALM,
    HandGesture.PINCH,
    HandGesture.FIST,
    HandGesture.OTHER,
)


@dataclass(frozen=True)
class HandSignalThresholds:
    visibility: float = 0.5  # pose landmark visibility
    match_shoulders: float = 0.6  # hand wrist to a pose wrist, in shoulder widths
    box_padding: float = 0.2  # without pose wrists: inside the primary box padded by this share
    down_pitch_deg: float = GlanceThresholds.pitch_deg
    frame_bottom: float = 0.98  # a pose wrist below this is out of view
    ear_faces: float = 0.55  # hand centre within this many face heights of an ear
    # ... and the hand reaches up to the ear. Measured in face heights below the ear: the
    # phone.mp4 call hand tops out 0.15-0.24 above it; chin rests (second_person.mp4,
    # talking.mp4) stay 0.19-0.33 below it.
    ear_top_faces: float = 0.05
    face_per_shoulder: float = 0.55  # face box height over shoulder width, when no face is seen
    face_inside: float = 0.9  # a "hand" this much inside a face box is the face itself
    veto_fingers: int = 3
    veto_inside: float = 0.6  # share of the phone box inside the padded hand box
    veto_padding: float = 0.15
    veto_max_confidence: float = 0.7


def _px(point: Sequence[float] | FloatArray, aspect: float) -> tuple[float, float]:
    """Normalized (x, y) to frame heights, so distances are not stretched by the aspect."""
    return float(point[0]) * aspect, float(point[1])


def _shoulder_width(pose: PersonPose, aspect: float, t: HandSignalThresholds) -> float | None:
    kp = pose.keypoints
    if kp[L.LEFT_SHOULDER, 3] < t.visibility or kp[L.RIGHT_SHOULDER, 3] < t.visibility:
        return None
    (x1, y1), (x2, y2) = _px(kp[L.LEFT_SHOULDER], aspect), _px(kp[L.RIGHT_SHOULDER], aspect)
    return hypot(x1 - x2, y1 - y2) or None


def _padded(box: BBox, share: float) -> BBox:
    dx, dy = box.width * share, box.height * share
    return BBox(box.x1 - dx, box.y1 - dy, box.x2 + dx, box.y2 + dy)


def assign_hands(
    hands: Sequence[HandObservation],
    pose: PersonPose | None,
    subject: BBox | None,
    aspect: float,
    t: HandSignalThresholds = HandSignalThresholds(),
) -> None:
    """Mark the primary's hands: inside their (padded) box, and near a wrist when the pose
    placed both. Without a box (tracking off) every hand near the pose counts."""
    wrists = []
    width = None
    if pose is not None:
        width = _shoulder_width(pose, aspect, t)
        wrists = [
            _px(pose.keypoints[i], aspect)
            for i in (L.LEFT_WRIST, L.RIGHT_WRIST)
            if pose.keypoints[i, 3] >= t.visibility
        ]
    area = _padded(subject, t.box_padding) if subject is not None else None
    for hand in hands:
        cx, cy = hand.bbox.center
        if area is not None and not (area.x1 <= cx <= area.x2 and area.y1 <= cy <= area.y2):
            # Outside the primary's box. Pose wrists alone are not enough: on talking.mp4 the
            # pose put a hidden wrist (visibility 0.79) on the other person's hand.
            hand.primary = False
        elif len(wrists) == 2 and width is not None:
            # Both wrists placed: another person's hand reaching into the box is not theirs.
            x, y = _px(hand.landmarks[0], aspect)
            hand.primary = min(hypot(x - wx, y - wy) for wx, wy in wrists) <= t.match_shoulders * width
        else:
            hand.primary = True


def real_hands(
    hands: Sequence[HandObservation], faces: Sequence[BBox], t: HandSignalThresholds = HandSignalThresholds()
) -> list[HandObservation]:
    """Drop "hands" lying within a face: the landmarker reads a nose and mouth as a fist
    (look_away.mp4 34-42 s, score 0.99, 100% inside the face box). A hand held to the ear
    sits beside the face (phone.mp4 call: 0% inside)."""
    return [hand for hand in hands if all(fraction_inside(hand.bbox, face) < t.face_inside for face in faces)]


def open_hand_phone(item: ObjectDetection, hands: Sequence[HandObservation], t: HandSignalThresholds) -> bool:
    return (
        item.label == ObjectClass.PHONE
        and item.confidence < t.veto_max_confidence
        and any(
            hand.fingers_extended >= t.veto_fingers
            and fraction_inside(item.bbox, _padded(hand.bbox, t.veto_padding)) >= t.veto_inside
            for hand in hands
        )
    )


def veto_phones(
    objects: ObjectsResult, hands: Sequence[HandObservation], t: HandSignalThresholds = HandSignalThresholds()
) -> ObjectsResult:
    kept = [item for item in objects.detections if not open_hand_phone(item, hands, t)]
    return objects if len(kept) == len(objects.detections) else replace(objects, detections=kept)


def raised_open_hands(
    hands: Sequence[HandObservation],
    pose: PersonPose | None,
    t: HandSignalThresholds = HandSignalThresholds(),
) -> bool:
    """Every primary hand is open and one is up at shoulder height or above."""
    mine = [hand for hand in hands if hand.primary]
    if not mine or pose is None or any(hand.fingers_extended < t.veto_fingers for hand in mine):
        return False
    kp = pose.keypoints
    shoulders = [kp[i, 1] for i in (L.LEFT_SHOULDER, L.RIGHT_SHOULDER) if kp[i, 3] >= t.visibility]
    return bool(shoulders) and any(hand.landmarks[0, 1] <= max(shoulders) for hand in mine)


def _ears(
    fused: FusedFeatures, pose: PersonPose | None, aspect: float, t: HandSignalThresholds
) -> list[tuple[float, float]]:
    if pose is not None:
        ears = [
            _px(pose.keypoints[i], aspect)
            for i in (L.LEFT_EAR, L.RIGHT_EAR)
            if pose.keypoints[i, 3] >= t.visibility
        ]
        if ears:
            return ears
    face = fused.gaze.face_bbox
    if face is None:
        return []
    _, cy = face.center
    return [_px((face.x1, cy), aspect), _px((face.x2, cy), aspect)]


def _face_height(
    fused: FusedFeatures, pose: PersonPose | None, aspect: float, t: HandSignalThresholds
) -> float | None:
    """The face box height, or its usual share of the shoulder width without a face."""
    face = fused.gaze.face_bbox
    if face is not None and face.height > 0:
        return face.height
    width = _shoulder_width(pose, aspect, t) if pose is not None else None
    return width * t.face_per_shoulder if width is not None else None


class HandSignals:
    """Per-session hand state: motion history and whether the hands have been seen yet."""

    def __init__(self, thresholds: HandSignalThresholds = HandSignalThresholds()) -> None:
        self.thresholds = thresholds
        self._motion = HandMotion()
        self._seen = False

    def update(self, fused: FusedFeatures, hands: list[HandObservation], pose: PersonPose | None) -> None:
        t, signals = self.thresholds, fused.signals
        width, height = fused.frame_size
        aspect = width / height if height else 1.0
        fused.hands = hands
        mine = [hand for hand in hands if hand.primary]
        signals.hands_visible = min(len(mine), 2)
        signals.hand_activity = self._motion.update(fused.timestamp, mine, aspect).value
        gestures = {hand.gesture for hand in mine}
        signals.hand_gesture = next((g.value for g in _GESTURE_ORDER if g in gestures), "none")
        signals.rude_gesture = HandGesture.MIDDLE_FINGER in gestures
        self._seen |= bool(mine)
        pitch = signals.head_pitch_deg
        wrists_in_view = pose is not None and any(
            pose.keypoints[i, 3] >= t.visibility and pose.keypoints[i, 1] < t.frame_bottom
            for i in (L.LEFT_WRIST, L.RIGHT_WRIST)
        )
        signals.hands_hidden_down = (
            self._seen and not mine and not wrists_in_view and pitch is not None and pitch <= t.down_pitch_deg
        )
        signals.ear_grip = self._ear_grip(fused, mine, pose, aspect)

    def _ear_grip(
        self, fused: FusedFeatures, mine: list[HandObservation], pose: PersonPose | None, aspect: float
    ) -> bool:
        t = self.thresholds
        ears = _ears(fused, pose, aspect, t)
        face = _face_height(fused, pose, aspect, t)
        if not ears or face is None:
            return False
        for hand in mine:
            if hand.gesture in _NOT_A_GRIP:
                continue
            cx, cy = _px(hand.bbox.center, aspect)
            ex, ey = min(ears, key=lambda ear: hypot(cx - ear[0], cy - ear[1]))
            near = hypot(cx - ex, cy - ey) <= face * t.ear_faces
            if near and hand.bbox.y1 <= ey + face * t.ear_top_faces:
                return True
        return False
