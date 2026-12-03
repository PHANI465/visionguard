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

from backend.core.types import ActivityLabel, SeverityLevel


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


class OverlayPerson(BaseModel):
    track_id: int | None = None
    keypoints: list[tuple[float, float, float]]  # 33 × (x, y, visibility), normalized
    bbox: tuple[float, float, float, float] | None = None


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


class OverlayEvent(_Event):
    """Per processed frame, WS only (never persisted). Dropped first under backpressure."""

    type: Literal["overlay"] = "overlay"
    sequence: int
    width: int
    height: int
    persons: list[OverlayPerson] = Field(default_factory=list)
    face: OverlayFace | None = None
    objects: list[OverlayObject] = Field(default_factory=list)
    severity: float = 0.0
    level: SeverityLevel = SeverityLevel.NONE


PipelineState = Literal["starting", "calibrating", "running", "reconnecting", "stopped", "error"]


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


class SessionLifecycleEvent(_Event):
    type: Literal["session"] = "session"
    event: Literal["started", "ended"]
    status: Literal["active", "completed", "error"]
    total_frames: int = 0
    message: str | None = None


VGEvent = Annotated[
    ActivityEvent | AnomalyEvent | OverlayEvent | StatusEvent | SessionLifecycleEvent,
    Field(discriminator="type"),
]
VG_EVENT_ADAPTER: TypeAdapter[VGEvent] = TypeAdapter(VGEvent)

# Event types a webhook may subscribe to (webhooks.event_types).
WEBHOOK_EVENT_TYPES: frozenset[str] = frozenset({"anomaly", "activity", "session"})
