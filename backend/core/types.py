"""Pipeline data contracts shared by every VisionGuard module.

OWNED BY THE LEAD. Do not edit in a feature branch; append a request to
docs/plan/CONTRACT_REQUESTS.md instead.

Conventions
-----------
* Images are RGB ``uint8`` arrays shaped ``(H, W, 3)``.
* All spatial coordinates are **normalized to [0, 1]** relative to the frame
  (x to the right, y down) unless a field says otherwise.
* Angles are in **degrees**. Head yaw is positive when the subject turns toward
  the image's right side; pitch is positive when looking up; roll is positive
  when the head tilts clockwise in the image.
* Timestamps are wall-clock UNIX epoch seconds (float).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum, StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
ImageArray = NDArray[np.uint8]


class SourceType(StrEnum):
    WEBCAM = "webcam"  # server-side OpenCV device index, e.g. "0"
    RTSP = "rtsp"  # rtsp:// or http(s):// stream URL
    FILE = "file"  # path to an uploaded/local video file
    BROWSER = "browser"  # JPEG frames pushed by the dashboard over WS /ws/ingest/{id}


@dataclass(slots=True)
class Frame:
    image: ImageArray  # RGB, (H, W, 3), C-contiguous
    timestamp: float
    source_id: str
    sequence: int  # 0-based, strictly increasing within a session

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


@dataclass(frozen=True, slots=True)
class BBox:
    """Axis-aligned box, normalized coordinates, x1<=x2, y1<=y2."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def iou(self, other: BBox) -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def to_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


# --------------------------------------------------------------------------- pose

POSE_NUM_LANDMARKS = 33


class PoseLandmark(IntEnum):
    """MediaPipe BlazePose topology (33 landmarks)."""

    NOSE = 0
    LEFT_EYE_INNER = 1
    LEFT_EYE = 2
    LEFT_EYE_OUTER = 3
    RIGHT_EYE_INNER = 4
    RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6
    LEFT_EAR = 7
    RIGHT_EAR = 8
    MOUTH_LEFT = 9
    MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_PINKY = 17
    RIGHT_PINKY = 18
    LEFT_INDEX = 19
    RIGHT_INDEX = 20
    LEFT_THUMB = 21
    RIGHT_THUMB = 22
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


# Skeleton edges for overlay drawing (frontend mirrors this list).
POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (0, 2), (0, 5), (2, 7), (5, 8), (9, 10),
)  # fmt: skip


class Posture(StrEnum):
    UPRIGHT = "upright"
    SLOUCHING = "slouching"
    TURNING = "turning"
    STANDING = "standing"  # W4: legs extended under the hips (tracker); labelled, never flagged
    UNKNOWN = "unknown"


@dataclass(slots=True)
class PoseFeatures:
    """Derived signals for the primary subject. Distances are divided by shoulder width."""

    shoulder_angle_deg: float  # shoulder line vs horizontal
    torso_lean_deg: float  # shoulder-mid→hip-mid vs vertical (or nose→shoulder-mid if hips hidden)
    body_yaw_proxy: float  # -1..1, from shoulder depth difference / apparent width
    left_hand_face_dist: float  # math.inf when the wrist is not visible
    right_hand_face_dist: float
    left_arm_extension: float  # 0 folded .. 1 straight
    right_arm_extension: float
    posture: Posture
    hand_near_face: bool
    hand_near_ear: bool
    reaching: bool


@dataclass(slots=True)
class PersonPose:
    keypoints: FloatArray  # (33, 4): x, y (normalized), z (MediaPipe relative depth), visibility 0..1
    bbox: BBox | None
    score: float
    track_id: int | None = None


@dataclass(slots=True)
class PoseResult:
    sequence: int
    persons: list[PersonPose]  # primary subject first (largest, most central)
    primary_features: PoseFeatures | None


# --------------------------------------------------------------------------- face / gaze


@dataclass(slots=True)
class GazeResult:
    sequence: int
    face_detected: bool
    face_count: int = 0
    face_bbox: BBox | None = None
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    roll_deg: float | None = None
    iris_offset: tuple[float, float] | None = None  # mean iris pos within eye, each in -1..1, (0,0)=centered
    gaze_region: int | None = None  # 3x3 row-major grid 0..8, 4=center; None if no face
    off_screen: bool = False
    stability: float | None = None  # 0..1, 1 = perfectly steady over the recent window
    ear: float | None = None  # mean eye aspect ratio
    mar: float | None = None  # mouth aspect ratio
    eyes_closed: bool = False
    landmarks: FloatArray | None = field(default=None, repr=False)  # (478, 3) — never serialized
    # every detected face, for snapshot blurring (face_bbox stays the primary face)
    face_boxes: list[BBox] = field(default_factory=list)


# --------------------------------------------------------------------------- objects


class ObjectClass(StrEnum):
    PERSON = "person"
    PHONE = "phone"
    EARBUDS = "earbuds"
    CHEAT_SHEET = "cheat_sheet"
    BOOK = "book"
    SECOND_SCREEN = "second_screen"
    UNAUTHORIZED_DEVICE = "unauthorized_device"
    ID_CARD = "id_card"


@dataclass(slots=True)
class ObjectDetection:
    label: ObjectClass
    raw_label: str  # model's own class name, e.g. "cell phone"
    confidence: float
    bbox: BBox
    track_id: int | None = None


@dataclass(slots=True)
class ObjectsResult:
    sequence: int
    detections: list[ObjectDetection]  # excludes PERSON
    persons: list[ObjectDetection]  # PERSON detections only
    person_count: int


# --------------------------------------------------------------------------- hands (W4 P3)


class HandGesture(StrEnum):
    """Static hand shape from finger joint angles (backend.hands.gestures)."""

    OPEN_PALM = "open_palm"  # at least four fingers straight
    FIST = "fist"
    POINT = "point"  # index only
    PEACE = "peace"  # index and middle
    THUMB = "thumb"  # thumb only (up or down)
    MIDDLE_FINGER = "middle_finger"  # rude: middle straight, index and ring curled
    PINCH = "pinch"  # thumb tip on the index tip: pen grip, OK sign
    OTHER = "other"  # relaxed or partly curled: resting, typing, gripping something


class HandActivity(StrEnum):
    """What the primary's hands are doing over the last couple of seconds."""

    NONE = "none"  # no hand of the primary visible
    STILL = "still"
    WRITING = "writing"  # pen grip, moving
    SCROLLING = "scrolling"  # the thumb moves on its own while the hand stays put
    MOVING = "moving"


@dataclass(slots=True)
class HandObservation:
    landmarks: FloatArray = field(repr=False)  # (21, 3): x, y normalized, z relative depth
    world: FloatArray = field(repr=False)  # (21, 3) metres around the hand centre
    side: str  # MediaPipe handedness label, lowercased ("left" / "right")
    score: float
    bbox: BBox
    gesture: HandGesture = HandGesture.OTHER
    fingers_extended: int = 0  # straight fingers, thumb excluded (0..4)
    pinched: bool = False
    primary: bool = False  # belongs to the primary subject


# --------------------------------------------------------------------------- fusion


@dataclass(slots=True)
class Signals:
    """Named per-frame scalars consumed by the rule engine and heuristic classifier.

    Rule JSON refers to these field names (plus the pseudo-signal ``activity``).
    """

    person_count: int = 0
    pose_present: bool = False
    face_present: bool = False
    face_count: int = 0
    head_yaw_deg: float | None = None
    head_pitch_deg: float | None = None
    head_roll_deg: float | None = None
    gaze_region: int | None = None
    gaze_off_screen: bool = False
    gaze_stability: float | None = None
    eyes_closed: bool = False
    ear: float | None = None
    mar: float | None = None
    mouth_open: bool = False
    posture: str = Posture.UNKNOWN.value
    hand_near_face: bool = False
    hand_near_ear: bool = False
    reaching: bool = False
    phone_visible: bool = False
    phone_near_hand: bool = False
    phone_near_face: bool = False
    book_visible: bool = False
    cheat_sheet_visible: bool = False
    second_screen_visible: bool = False
    earbuds_visible: bool = False
    unauthorized_device_visible: bool = False
    # W3 people tracking. subject_mismatch: the person in the primary seat is not the
    # session's enrolled subject (re-ID). phone_interaction: the primary's current
    # PhoneInteraction value, or "none".
    subject_mismatch: bool = False
    phone_interaction: str = "none"
    # W4. presence: the primary's PresenceState value. "away" = visible outside their own seat,
    # "absent" = the enrolled subject is not visible. Without tracking it is present/absent from
    # pose/face. down_glances: head-down looks of >= 2 s without writing motion in the last 60 s.
    presence: str = "present"
    down_glances: int = 0
    # W4 P3 hands (the primary's hands from the hand landmarker). hand_gesture: the most notable
    # HandGesture value, or "none". rude_gesture: a middle finger. hand_activity: HandActivity
    # value. hands_hidden_down: head down with neither hand in view, once hands have been seen
    # this session. ear_grip: a curled hand held at the ear (a phone held edge-on, an earpiece).
    hands_visible: int = 0
    hand_gesture: str = "none"
    rude_gesture: bool = False
    hand_activity: str = HandActivity.NONE.value
    hands_hidden_down: bool = False
    ear_grip: bool = False
    # W4 framing gate: the camera moved mid-session and monitoring is paused until it is back.
    camera_moved: bool = False
    # W4 framing gate: the subject has been outside the framing range (face position or size,
    # shoulders) for a while and was asked to readjust. Monitoring continues.
    framing_off: bool = False
    # W4 P4 audio (sessions with sound monitoring; all false/None without it). audio_active: sound
    # arrived in the last few seconds. sound_db: the latest second's level (dBFS). sound_label:
    # what is heard ("speech", "whispering", a ringtone or noise class, "quiet"). speech /
    # whispering / phone_ring: heard in the last moments. background_noise: sustained sound that
    # is not speech or desk work (the quiet-room rule). second_voice: speech while the subject's
    # mouth stays still (someone else talking, a call on speaker, a recording).
    audio_active: bool = False
    sound_db: float | None = None
    sound_label: str = "none"
    speech: bool = False
    whispering: bool = False
    phone_ring: bool = False
    background_noise: bool = False
    second_voice: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def field_names(cls) -> frozenset[str]:
        return frozenset(cls.__dataclass_fields__)


# --------------------------------------------------------------------------- people (W3)


class PresenceState(StrEnum):
    PRESENT = "present"  # visible, in their own seat
    AWAY = "away"  # visible, outside their own seat (or no seat assigned yet)
    ABSENT = "absent"  # not visible


class PhoneInteraction(StrEnum):
    """Face-phone interaction type (FPI) of one person's current phone use."""

    CALLING = "calling"  # phone at the ear / side of the face
    TEXTING = "texting"  # phone in hand below the chin, head pitched down
    BROWSING = "browsing"  # phone raised toward the face, face turned to it
    HOLDING = "holding"  # phone associated with the person, none of the above


@dataclass(slots=True)
class TrackedPerson:
    """One person visible in this frame, with a session-scoped identity.

    ``person_id`` is 1-based and stable across occlusion and leaving/re-entering the
    frame (re-ID). Absent people are not listed here; they appear only in
    ``PersonEvent``s. Appearance embeddings never live on this type.
    """

    person_id: int
    bbox: BBox
    state: PresenceState  # PRESENT or AWAY (visible people only)
    track_id: int | None = None  # raw tracker id this frame
    seat: int | None = None  # 1-based seat index, None until assigned
    is_primary: bool = False  # activity, gaze and Signals describe this person
    pose_index: int | None = None  # index into PoseResult.persons; None for box-only tracks
    phone: PhoneInteraction | None = None  # current interaction; None without a phone
    standing: bool = False  # W4: legs extended under the hips this frame


@dataclass(slots=True)
class FusedFeatures:
    sequence: int
    timestamp: float
    source_id: str
    vector: FloatArray  # shape (FEATURE_DIM,), see backend.core.features
    signals: Signals
    pose: PoseResult
    gaze: GazeResult
    objects: ObjectsResult
    frame_size: tuple[int, int]  # (width, height) of the source frame
    latency_ms: dict[str, float] = field(default_factory=dict)  # per stage, e.g. {"pose": 21.3}
    people: list[TrackedPerson] = field(default_factory=list)  # empty when tracking is disabled
    hands: list[HandObservation] = field(default_factory=list)  # W4 P3, every hand in view


# --------------------------------------------------------------------------- activity


class ActivityLabel(StrEnum):
    FOCUSED_WORK = "focused_work"
    READING = "reading"
    WRITING = "writing"
    TALKING = "talking"
    PHONE_USE = "phone_use"
    LOOKING_AWAY = "looking_away"
    REACHING = "reaching"
    IDLE = "idle"
    ABSENT = "absent"
    MULTIPLE_PEOPLE = "multiple_people"


PRODUCTIVE_LABELS: frozenset[ActivityLabel] = frozenset(
    {ActivityLabel.FOCUSED_WORK, ActivityLabel.READING, ActivityLabel.WRITING}
)


@dataclass(slots=True)
class ActivityPrediction:
    label: ActivityLabel
    confidence: float
    probabilities: dict[ActivityLabel, float]
    window_start_ts: float
    window_end_ts: float
    model: str  # e.g. "heuristic-v1", "gru-v1"
    changed: bool = False  # label differs from the previous emitted label


# --------------------------------------------------------------------------- anomaly


class SeverityLevel(StrEnum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(slots=True)
class AnomalyResult:
    timestamp: float
    score: float  # final smoothed score 0..1 (drives level)
    raw_score: float  # max(rule_score, deviation_score) before smoothing
    rule_score: float
    deviation_score: float
    level: SeverityLevel
    flags: list[str]  # ids of rules currently active
    new_flags: list[str]  # rules that became active on this update
    is_event: bool  # True => emit an AnomalyDetected event now
    baseline_ready: bool
    baseline_progress: float  # 0..1
