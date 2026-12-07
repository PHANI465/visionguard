"""Event models: the single wire format for the in-process bus, Redis fan-out,
WebSocket messages (``/ws/session/{id}``) and webhook payloads.

OWNED BY THE LEAD. Every model serializes with ``model_dump(mode="json")`` to
exactly the JSON documented in docs/plan/02-CONTRACTS.md.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from backend.core.types import ActivityLabel, PhoneInteraction, Posture, PresenceState, SeverityLevel


def utcnow() -> datetime:
    return datetime.now(UTC)


def ts_to_dt(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=UTC)


class _Event(BaseModel):
    model_config = ConfigDict(frozen=True, use_enum_values=False)

    session_id: UUID
    timestamp: datetime = Field(default_factory=utcnow)


class ActivityEvent(_Event):
    """Emitted on every classification (default 1 Hz). Persisted to activity_logs."""

    type: Literal["activity"] = "activity"
    label: ActivityLabel
    confidence: float = Field(ge=0.0, le=1.0)
    changed: bool
    probabilities: dict[ActivityLabel, float] = Field(default_factory=dict)
    model: str
    frame_number: int
    feature_vector: list[float] | None = Field(default=None, exclude=True)  # DB only, never sent on WS


class AnomalyEvent(_Event):
    """Emitted when a severity level is entered/raised or a new rule fires. Persisted to anomaly_events."""

    type: Literal["anomaly"] = "anomaly"
    event_id: UUID = Field(default_factory=uuid4)
    severity: float = Field(ge=0.0, le=1.0)
    level: SeverityLevel
    flags: list[str]
    new_flags: list[str] = Field(default_factory=list)
    rule_score: float
    deviation_score: float
    activity_label: ActivityLabel | None = None
    frame_number: int
    snapshot_path: str | None = Field(default=None, exclude=True)  # server-side path, never sent
    snapshot_url: str | None = None  # filled by the API layer: /api/v1/events/{event_id}/snapshot


PersonEventKind = Literal["appeared", "state_changed", "left", "returned", "seat_changed", "subject_mismatch"]


class PersonEvent(_Event):
    """A person's identity/presence change (W3). Persisted to person_events. WS + webhooks.

    ``state`` is the person's presence *after* the event, so presence intervals are the
    run-length of ``state`` per person. Open intervals close at the session's end; no
    ``left`` is emitted for people still visible when the session stops.
    * ``appeared``: first sighting of a new person_id (state present or away).
    * ``state_changed``: present <-> away while visible.
    * ``left``: no longer visible (state absent). ``returned``: re-identified after
      ``left``; ``absent_s`` is how long they were gone.
    * ``seat_changed``: seat assigned (``previous_seat`` None) or moved to another seat.
    * ``subject_mismatch``: someone other than the enrolled subject holds the primary
      seat (``person_id`` is that occupant).
    """

    type: Literal["person"] = "person"
    person_id: int = Field(ge=1)
    event: PersonEventKind
    state: PresenceState
    seat: int | None = None
    previous_seat: int | None = None
    absent_s: float | None = Field(default=None, ge=0.0)
    is_primary: bool = False
    frame_number: int


class PhoneEpisodeEvent(_Event):
    """Start/end of one person's continuous phone use (W3). Upserted into phone_episodes.

    ``interaction`` is the dominant type so far; ``interaction_seconds`` breaks the
    episode down per type. ``duration_s`` is measured on frame timestamps.
    """

    type: Literal["phone_episode"] = "phone_episode"
    episode_id: UUID = Field(default_factory=uuid4)
    person_id: int = Field(ge=1)
    event: Literal["started", "ended"]
    started_at: datetime
    ended_at: datetime | None = None
    duration_s: float = Field(default=0.0, ge=0.0)
    interaction: PhoneInteraction
    interaction_seconds: dict[PhoneInteraction, float] = Field(default_factory=dict)
    frame_number: int


class OverlayPerson(BaseModel):
    track_id: int | None = None
    keypoints: list[tuple[float, float, float]]  # 33 × (x, y, visibility), normalized; [] for box-only people
    bbox: tuple[float, float, float, float] | None = None
    person_id: int | None = None  # W3: session-scoped identity (None when tracking is off)
    seat: int | None = None
    state: PresenceState | None = None
    phone: PhoneInteraction | None = None
    posture: Posture | None = None  # W4: "standing" for anyone; the primary's pose posture otherwise


class OverlayFace(BaseModel):
    bbox: tuple[float, float, float, float] | None = None
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None
    gaze_region: int | None = None
    off_screen: bool = False
    eyes_closed: bool = False


class OverlayObject(BaseModel):
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]
    track_id: int | None = None


class OverlayHand(BaseModel):
    """W4 P3: one hand from the hand landmarker."""

    landmarks: list[tuple[float, float]]  # 21 × (x, y), normalized
    side: str
    gesture: str
    primary: bool = False


class OverlayAudio(BaseModel):
    """What the microphone hears (sessions with sound monitoring)."""

    level_db: float | None = None
    label: str = "none"
    speech: bool = False


class OverlayEvent(_Event):
    """Per processed frame, WS only (never persisted). Dropped first under backpressure."""

    type: Literal["overlay"] = "overlay"
    sequence: int
    width: int
    height: int
    persons: list[OverlayPerson] = Field(default_factory=list)
    face: OverlayFace | None = None
    objects: list[OverlayObject] = Field(default_factory=list)
    hands: list[OverlayHand] = Field(default_factory=list)
    audio: OverlayAudio | None = None
    severity: float = 0.0
    level: SeverityLevel = SeverityLevel.NONE


# "framing": live sources only, monitoring waits for (start) or is paused by (camera moved) the
# framing gate; the status message carries the guidance.
PipelineState = Literal["starting", "framing", "calibrating", "running", "reconnecting", "stopped", "error"]

FramingCheckId = Literal["face", "position", "distance", "shoulders", "hands"]


class FramingCheckStatus(BaseModel):
    """One camera setup check. ``required`` false: advice only (hands and desk in view)."""

    id: FramingCheckId
    ok: bool
    required: bool = True


class FramingStatus(BaseModel):
    """The W4 framing gate, for the camera setup screen (live sources only).

    phase: ``checking`` (setup: monitoring starts once every required check holds for the hold
    time; ``hold_progress`` counts it up), ``ok``, ``readjust`` (out of range for a while: asked
    to readjust, monitoring continues) or ``moved`` (the camera moved: paused). ``zone`` is the
    one framing range: where the face centre must stay, (x1, y1, x2, y2) normalized to the frame.
    ``face_height`` is the allowed face box height, a share of the frame height.
    """

    phase: Literal["checking", "ok", "readjust", "moved"]
    checks: list[FramingCheckStatus] = Field(default_factory=list)
    hold_progress: float = Field(default=0.0, ge=0.0, le=1.0)
    zone: tuple[float, float, float, float]
    face_height: tuple[float, float]


class StatusEvent(_Event):
    """Pipeline health, emitted at least every 2 s and on every state change. WS only."""

    type: Literal["status"] = "status"
    state: PipelineState
    fps: float = 0.0
    latency_ms_p50: float = 0.0
    latency_ms_p95: float = 0.0
    baseline_progress: float = Field(default=0.0, ge=0.0, le=1.0)
    frames_processed: int = 0
    frames_dropped: int = 0
    message: str | None = None
    framing: FramingStatus | None = None


class SessionLifecycleEvent(_Event):
    type: Literal["session"] = "session"
    event: Literal["started", "ended"]
    status: Literal["active", "completed", "error"]
    total_frames: int = 0
    message: str | None = None


VGEvent = Annotated[
    ActivityEvent
    | AnomalyEvent
    | OverlayEvent
    | StatusEvent
    | SessionLifecycleEvent
    | PersonEvent
    | PhoneEpisodeEvent,
    Field(discriminator="type"),
]
VG_EVENT_ADAPTER: TypeAdapter[VGEvent] = TypeAdapter(VGEvent)

# Event types a webhook may subscribe to (webhooks.event_types).
WEBHOOK_EVENT_TYPES: frozenset[str] = frozenset({"anomaly", "activity", "session", "person", "phone_episode"})
WebhookEventType = Literal["anomaly", "activity", "session", "person", "phone_episode"]
