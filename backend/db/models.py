"""SQLAlchemy 2.0 ORM models. Spec tables plus the additions from brief D.

Timestamps are timezone-aware UTC. Durations are stored as float seconds
(spec ``INTERVAL`` → seconds; simpler to aggregate and serialize).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, ClassVar

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    false,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict[Any, Any]] = {dict[str, Any]: JSONB, list[str]: ARRAY(Text)}


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(primary_key=True, default=uuid.uuid4)


def _now() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = _uuid_pk()
    username: Mapped[str] = mapped_column(String(50), unique=True)
    email: Mapped[str] = mapped_column(String(255), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20), default="viewer")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = _now()


class RefreshToken(Base):
    __tablename__ = "refresh_tokens"

    jti: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _now()


class Session(Base):
    __tablename__ = "sessions"
    __table_args__ = (
        Index("idx_sessions_user_status", "user_id", "status"),
        Index("idx_sessions_started", "started_at"),  # btree scans backwards for DESC
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    source_type: Mapped[str] = mapped_column(String(20))
    source_id: Mapped[str] = mapped_column(String(500))
    rules_profile: Mapped[str] = mapped_column(String(50))
    target_fps: Mapped[float] = mapped_column(Float, default=5.0)
    status: Mapped[str] = mapped_column(String(20), default="active")
    started_at: Mapped[datetime] = _now()
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    total_frames: Mapped[int] = mapped_column(Integer, default=0)
    notes: Mapped[str | None] = mapped_column(Text)
    error_message: Mapped[str | None] = mapped_column(Text)
    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, default=dict)
    # The full RuleProfile JSON the session ran with (W3): later edits to the profile
    # don't change what a past session's events mean. NULL for sessions before 0002.
    profile_snapshot: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    record: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    audio: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())

    summary: Mapped[SessionSummary | None] = relationship(
        back_populates="session", uselist=False, lazy="raise", passive_deletes=True
    )


class ActivityLog(Base):
    __tablename__ = "activity_logs"
    __table_args__ = (Index("idx_activity_session_time", "session_id", "timestamp"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    activity_label: Mapped[str] = mapped_column(String(30))
    confidence: Mapped[float] = mapped_column(Float)
    feature_vector: Mapped[list[float] | None] = mapped_column(JSONB)
    frame_number: Mapped[int | None] = mapped_column(Integer)
    model: Mapped[str | None] = mapped_column(String(50))


class AnomalyEventRow(Base):
    __tablename__ = "anomaly_events"
    __table_args__ = (
        Index("idx_anomaly_session_severity", "session_id", "severity_level"),
        Index("idx_anomaly_session_time", "session_id", "timestamp"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    severity_score: Mapped[float] = mapped_column(Float)
    severity_level: Mapped[str] = mapped_column(String(10))
    flags: Mapped[list[str]] = mapped_column(ARRAY(Text))
    rule_score: Mapped[float | None] = mapped_column(Float)
    deviation_score: Mapped[float | None] = mapped_column(Float)
    activity_label: Mapped[str | None] = mapped_column(String(30))
    frame_number: Mapped[int | None] = mapped_column(Integer)
    snapshot_path: Mapped[str | None] = mapped_column(String(500))
    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, default=dict)


class SessionSummary(Base):
    __tablename__ = "session_summaries"

    id: Mapped[uuid.UUID] = _uuid_pk()
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), unique=True)
    total_duration_s: Mapped[float] = mapped_column(Float)
    activity_breakdown: Mapped[dict[str, Any]] = mapped_column(JSONB)
    activity_seconds: Mapped[dict[str, Any]] = mapped_column(JSONB)
    anomaly_count: Mapped[int] = mapped_column(Integer, default=0)
    anomaly_count_by_level: Mapped[dict[str, Any]] = mapped_column(JSONB)
    max_severity: Mapped[float] = mapped_column(Float, default=0.0)
    avg_severity: Mapped[float] = mapped_column(Float, default=0.0)
    focus_score: Mapped[float | None] = mapped_column(Float)
    top_flags: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    people_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    phone_seconds: Mapped[float] = mapped_column(Float, default=0.0, server_default="0")
    phone_episode_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    generated_at: Mapped[datetime] = _now()

    session: Mapped[Session] = relationship(back_populates="summary", lazy="raise")


class PersonEventRow(Base):
    """backend.core.events.PersonEvent. Presence intervals are derived from these rows."""

    __tablename__ = "person_events"
    __table_args__ = (Index("idx_person_events_session_person_time", "session_id", "person_id", "timestamp"),)

    id: Mapped[uuid.UUID] = _uuid_pk()
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    person_id: Mapped[int] = mapped_column(Integer)
    event: Mapped[str] = mapped_column(String(20))
    state: Mapped[str] = mapped_column(String(10))
    seat: Mapped[int | None] = mapped_column(Integer)
    previous_seat: Mapped[int | None] = mapped_column(Integer)
    absent_s: Mapped[float | None] = mapped_column(Float)
    is_primary: Mapped[bool] = mapped_column(Boolean, default=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    frame_number: Mapped[int | None] = mapped_column(Integer)


class PhoneEpisodeRow(Base):
    """backend.core.events.PhoneEpisodeEvent, upserted by episode_id ("started", then "ended")."""

    __tablename__ = "phone_episodes"
    __table_args__ = (Index("idx_phone_episodes_session_start", "session_id", "started_at"),)

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True)  # = episode_id
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    person_id: Mapped[int] = mapped_column(Integer)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    duration_s: Mapped[float] = mapped_column(Float, default=0.0)
    interaction: Mapped[str] = mapped_column(String(10))
    interaction_seconds: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)


class LabelFeedbackRow(Base):
    """A human verdict on one live prediction (the Monitor feedback panel).

    ``item_key`` identifies the prediction within the session (``activity:<frame>``,
    ``anomaly:<event_id>``, ...), so marking the same item again updates the verdict.
    Activity rows carry the segment ``[start_at, end_at)`` they judge, which makes
    corrected rows usable as ground-truth intervals.
    """

    __tablename__ = "label_feedback"
    __table_args__ = (
        Index("uq_label_feedback_session_item", "session_id", "item_key", unique=True),
        Index("idx_label_feedback_session_start", "session_id", "start_at"),
    )

    id: Mapped[uuid.UUID] = _uuid_pk()
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    item_key: Mapped[str] = mapped_column(String(80))
    kind: Mapped[str] = mapped_column(String(20))
    predicted: Mapped[str] = mapped_column(String(200))
    verdict: Mapped[str] = mapped_column(String(10))
    corrected_label: Mapped[str | None] = mapped_column(String(30))
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    frame_number: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = _now()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class RulesProfileRow(Base):
    __tablename__ = "rules_profiles"

    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(String(50), unique=True)
    description: Mapped[str] = mapped_column(Text, default="")
    definition: Mapped[dict[str, Any]] = mapped_column(JSONB)  # full RuleProfile JSON
    is_builtin: Mapped[bool] = mapped_column(Boolean, default=False)
    created_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = _now()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Webhook(Base):
    __tablename__ = "webhooks"

    id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    url: Mapped[str] = mapped_column(String(500))
    secret: Mapped[str] = mapped_column(String(128))
    event_types: Mapped[list[str]] = mapped_column(ARRAY(Text))
    min_level: Mapped[str] = mapped_column(String(10), default="low")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    failure_count: Mapped[int] = mapped_column(Integer, default=0)
    last_status: Mapped[int | None] = mapped_column(Integer)
    last_delivery_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = _now()


class Upload(Base):
    __tablename__ = "uploads"

    id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    filename: Mapped[str] = mapped_column(String(255))
    stored_path: Mapped[str] = mapped_column(String(500))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    duration_s: Mapped[float] = mapped_column(Float)
    fps: Mapped[float] = mapped_column(Float)
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = _now()


class AppSetting(Base):
    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(50), primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSONB)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
