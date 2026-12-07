"""Request/response models for /api/v1 (exact shapes from docs/plan/02-CONTRACTS.md)."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated, Any, Generic, Literal, TypeVar
from uuid import UUID

from email_validator import EmailNotValidError, validate_email
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.core.events import PipelineState, WebhookEventType
from backend.core.types import ActivityLabel, PhoneInteraction, PresenceState, SeverityLevel, SourceType

Role = Literal["admin", "monitor", "viewer"]
LevelName = Literal["low", "medium", "high"]
T = TypeVar("T")


_DOMAIN_LABEL = re.compile(r"^(?!-)[a-z0-9-]{1,63}(?<!-)$")


def _email(value: str) -> str:
    """Email syntax check that also accepts internal domains (.local, .internal, .lan).

    Self-hosted deployments often use special-use domains, which pydantic's EmailStr
    rejects. The local part is validated by email-validator, the domain by label syntax.
    """
    local, at, domain = value.strip().rpartition("@")
    domain = domain.lower().rstrip(".")
    labels = domain.split(".")
    if not at or not local or len(labels) < 2 or not all(_DOMAIN_LABEL.match(label) for label in labels):
        raise ValueError("value is not a valid email address")
    try:
        local = validate_email(f"{local}@example.com", check_deliverability=False).local_part
    except EmailNotValidError as exc:
        raise ValueError(str(exc)) from None
    return f"{local}@{domain}"


Email = Annotated[str, Field(max_length=255, json_schema_extra={"format": "email"}), AfterValidator(_email)]


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    page_size: int


# --------------------------------------------------------------------------- auth / users


class RegisterIn(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$")
    email: Email
    password: str = Field(min_length=10, max_length=72)


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=255)  # username or email
    password: str = Field(min_length=1, max_length=200)


class RefreshIn(BaseModel):
    refresh_token: str


class TokenOut(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105  # OAuth2 token type name, not a secret
    expires_in: int


class AuthConfigOut(BaseModel):
    allow_registration: bool
    needs_admin: bool


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    username: str
    email: str
    role: Role
    is_active: bool
    created_at: datetime


class UserCreateIn(RegisterIn):
    role: Role = "viewer"


class UserPatchIn(BaseModel):
    role: Role | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=10, max_length=72)


class UserDirectoryItem(BaseModel):
    id: UUID
    username: str


# --------------------------------------------------------------------------- sessions


class SessionSummaryOut(BaseModel):
    session_id: UUID
    total_duration_s: float
    activity_breakdown: dict[str, float]
    activity_seconds: dict[str, float]
    anomaly_count: int
    anomaly_count_by_level: dict[str, int]
    max_severity: float
    avg_severity: float
    focus_score: float | None
    top_flags: list[dict[str, Any]]
    people_count: int = 0  # distinct tracked people (0 when tracking was off)
    phone_seconds: float = 0.0  # summed over everyone's phone episodes
    phone_episode_count: int = 0
    generated_at: datetime


class SessionLive(BaseModel):
    """Live pipeline state of an active session served by this API process (proctor ranking)."""

    state: PipelineState
    level: SeverityLevel
    severity: float = Field(ge=0.0, le=1.0)
    activity: ActivityLabel | None
    people: int
    fps: float


class SessionCreateIn(BaseModel):
    source_type: SourceType
    source_id: str = Field(default="0", max_length=500)
    rules_profile: str = Field(default="workspace_balanced", max_length=50)
    target_fps: float = Field(default=5.0, ge=1, le=30)
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Save the raw frames as an MP4 for later review and training (W4 P2). Faces are not blurred.
    record: bool = False
    # Listen for speech, a second voice, a phone ringing and background noise (W4 P4): the
    # browser microphone, or a video file's own sound. Sound is analyzed, never stored.
    audio: bool = False

    @field_validator("metadata")
    @classmethod
    def _small_metadata(cls, v: dict[str, Any]) -> dict[str, Any]:
        if len(v) > 50:
            raise ValueError("metadata may have at most 50 keys")
        return v


class SessionPatchIn(BaseModel):
    status: Literal["completed"] | None = None
    notes: str | None = Field(default=None, max_length=10_000)
    metadata: dict[str, Any] | None = None


class SessionOut(BaseModel):
    id: UUID
    user_id: UUID | None
    source_type: SourceType
    source_id: str
    rules_profile: str
    target_fps: float
    status: Literal["active", "completed", "error"]
    started_at: datetime
    ended_at: datetime | None
    total_frames: int
    notes: str | None
    error_message: str | None
    metadata: dict[str, Any]
    websocket_url: str
    ingest_url: str | None
    duration_s: float
    focus_score: float | None
    anomaly_count: int
    max_severity: float
    live: SessionLive | None = None  # null unless the session is running in this API process
    summary: SessionSummaryOut | None
    record: bool = False  # recording was requested at create
    audio: bool = False  # sound monitoring was requested at create
    recording: RecordingOut | None = None  # set once the recording is finalized (session ended)


class RecordingGapOut(BaseModel):
    at_s: float  # video time of the first frame after the cut
    skipped_s: float  # session time removed at that point


class RecordingOut(BaseModel):
    """A finished recording. Video second ``t`` shows session time ``started_at + t``, plus the
    ``gaps`` cut before ``t``."""

    url: str  # append ?token=<access token>: a <video> element can't send an Authorization header
    started_at: datetime
    duration_s: float
    fps: float
    width: int
    height: int
    codec: str  # "avc1" plays in browsers; "mp4v" is download-only
    gaps: list[RecordingGapOut]


class TimelineSegment(BaseModel):
    start: datetime
    end: datetime
    label: str
    confidence: float
    frame_number: int | None = None  # where the segment starts; keys review feedback like the live feed


class TimelineAnomaly(BaseModel):
    id: UUID
    timestamp: datetime
    severity: float
    level: str
    flags: list[str]
    frame_number: int | None = None


class TimelineOut(BaseModel):
    session_id: UUID
    started_at: datetime
    ended_at: datetime | None
    segments: list[TimelineSegment]
    anomalies: list[TimelineAnomaly]


# --------------------------------------------------------------------------- people (W3)


class PersonSummaryOut(BaseModel):
    person_id: int
    label: str  # "P1", "P2", ...
    seat: int | None
    is_primary: bool  # primary at the person's latest event
    first_seen: datetime | None
    last_seen: datetime | None  # session end / now if still visible
    present_s: float
    away_s: float
    absent_s: float
    departures: int
    phone_s: float
    phone_episodes: int


class PresenceIntervalOut(BaseModel):
    person_id: int
    state: PresenceState
    start: datetime
    end: datetime


class PeopleOut(BaseModel):
    session_id: UUID
    people: list[PersonSummaryOut]
    intervals: list[PresenceIntervalOut]


class PhoneEpisodeOut(BaseModel):
    id: UUID
    session_id: UUID
    person_id: int
    started_at: datetime
    ended_at: datetime | None  # null while the episode is open
    duration_s: float
    interaction: PhoneInteraction
    interaction_seconds: dict[PhoneInteraction, float]


# --------------------------------------------------------------------------- label feedback

FeedbackKind = Literal["activity", "anomaly", "person", "phone_episode"]
FeedbackVerdict = Literal["correct", "wrong"]


class FeedbackIn(BaseModel):
    """A verdict on one live prediction. Re-sending the same ``item_key`` updates it."""

    item_key: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_:.-]+$")
    kind: FeedbackKind
    predicted: str = Field(min_length=1, max_length=200)
    verdict: FeedbackVerdict
    corrected_label: ActivityLabel | None = None  # activity rows marked wrong only
    start_at: datetime
    end_at: datetime | None = None  # null while the activity segment is still open
    frame_number: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _consistent(self) -> FeedbackIn:
        if self.corrected_label is not None:
            if self.kind != "activity":
                raise ValueError("corrected_label is only valid for activity feedback")
            if self.verdict != "wrong":
                raise ValueError("corrected_label requires verdict 'wrong'")
            if self.corrected_label.value == self.predicted:
                raise ValueError("corrected_label must differ from the predicted label")
        if self.end_at is not None and self.end_at < self.start_at:
            raise ValueError("end_at must not be before start_at")
        return self


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    session_id: UUID
    item_key: str
    kind: FeedbackKind
    predicted: str
    verdict: FeedbackVerdict
    corrected_label: ActivityLabel | None
    start_at: datetime
    end_at: datetime | None
    frame_number: int | None
    updated_at: datetime


class FeedbackLabelStats(BaseModel):
    """Verdict counts for one predicted value (an activity label, an anomaly flag set, ...)."""

    kind: FeedbackKind
    predicted: str
    correct: int
    wrong: int
    accuracy: float


class FeedbackConfusion(BaseModel):
    """Activity segments marked wrong with a correction: predicted → what it really was."""

    predicted: str
    actual: ActivityLabel
    count: int


class FeedbackSummaryOut(BaseModel):
    session_id: UUID
    total: int
    correct: int
    wrong: int
    accuracy: float | None  # null until something has been marked
    by_prediction: list[FeedbackLabelStats]
    confusion: list[FeedbackConfusion]
    items: list[FeedbackOut]


# --------------------------------------------------------------------------- uploads / events


class UploadOut(BaseModel):
    upload_id: UUID
    filename: str
    size_bytes: int
    duration_s: float
    fps: float
    width: int
    height: int


class AnomalyEventOut(BaseModel):
    id: UUID
    session_id: UUID
    timestamp: datetime
    severity: float
    level: str
    flags: list[str]
    rule_score: float | None
    deviation_score: float | None
    activity_label: str | None
    frame_number: int | None
    snapshot_url: str | None
    metadata: dict[str, Any]


# --------------------------------------------------------------------------- analytics


class AnalyticsSummaryOut(BaseModel):
    sessions: int
    total_duration_s: float
    avg_focus_score: float | None
    anomaly_count: int
    high_severity_count: int
    most_common_activity: str | None


class ActivityBreakdownOut(BaseModel):
    seconds: dict[str, float]
    fractions: dict[str, float]


class AnomalyBucket(BaseModel):
    bucket_start: datetime
    low: int = 0
    medium: int = 0
    high: int = 0


class AnomalyTrendOut(BaseModel):
    buckets: list[AnomalyBucket]


class FocusPoint(BaseModel):
    bucket_start: datetime
    avg_focus_score: float | None
    sessions: int


class FocusTrendOut(BaseModel):
    points: list[FocusPoint]


class HeatCell(BaseModel):
    weekday: int
    hour: int
    count: int


class HeatmapOut(BaseModel):
    cells: list[HeatCell]


class CompareItem(BaseModel):
    id: UUID
    name: str
    focus_score: float | None
    activity_breakdown: dict[str, float]
    anomaly_count: int
    max_severity: float
    total_duration_s: float


class CompareOut(BaseModel):
    items: list[CompareItem]


# --------------------------------------------------------------------------- config / webhooks


class ProfileListItem(BaseModel):
    name: str
    description: str
    is_builtin: bool
    rule_count: int


class RetentionConfig(BaseModel):
    retention_days: int = Field(ge=1, le=3650)
    save_flagged_frames: bool
    blur_faces: bool


class RetentionStatus(BaseModel):
    last_purge_at: datetime | None = None
    last_purged_sessions: int | None = None


class RetentionOut(RetentionConfig, RetentionStatus):
    """The retention settings plus the last purge (read-only)."""


class PurgeReport(BaseModel):
    """What a purge deleted, or with ``dry_run`` what it would delete."""

    dry_run: bool
    ran_at: datetime
    cutoff: datetime
    sessions: int
    uploads: int
    snapshot_bytes: int
    recording_bytes: int
    upload_bytes: int


class SignalInfo(BaseModel):
    name: str
    type: Literal["bool", "number", "string"]


class SignalsOut(BaseModel):
    signals: list[SignalInfo]
    activity_labels: list[str]


class WebhookCreateIn(BaseModel):
    url: str = Field(max_length=500, pattern=r"^https?://")
    event_types: list[WebhookEventType] = Field(min_length=1)
    min_level: LevelName = "low"


class WebhookPatchIn(BaseModel):
    is_active: bool | None = None
    event_types: list[WebhookEventType] | None = Field(default=None, min_length=1)
    min_level: LevelName | None = None


class WebhookOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    url: str
    event_types: list[str]
    min_level: str
    is_active: bool
    created_at: datetime
    failure_count: int
    last_status: int | None
    last_delivery_at: datetime | None


class WebhookCreatedOut(WebhookOut):
    secret: str


class WebhookTestOut(BaseModel):
    delivered: bool
    status_code: int | None
    latency_ms: float
    error: str | None
