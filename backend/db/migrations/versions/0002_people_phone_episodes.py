"""W3: person events, phone episodes, profile snapshot, people/phone summary columns

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-04 15:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "person_events",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("session_id", sa.Uuid(), nullable=False),
        sa.Column("person_id", sa.Integer(), nullable=False),
        sa.Column("event", sa.String(length=20), nullable=False),
        sa.Column("state", sa.String(length=10), nullable=False),
        sa.Column("seat", sa.Integer(), nullable=True),
        sa.Column("previous_seat", sa.Integer(), nullable=True),
        sa.Column("absent_s", sa.Float(), nullable=True),
        sa.Column("is_primary", sa.Boolean(), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("frame_number", sa.Integer(), nullable=True),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "idx_person_events_session_person_time",
        "person_events",
        ["session_id", "person_id", "timestamp"],
        unique=False,
    )
    op.create_table(
        "phone_episodes",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("session_id", sa.Uuid(), nullable=False),
        sa.Column("person_id", sa.Integer(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_s", sa.Float(), nullable=False),
        sa.Column("interaction", sa.String(length=10), nullable=False),
        sa.Column("interaction_seconds", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "idx_phone_episodes_session_start", "phone_episodes", ["session_id", "started_at"], unique=False
    )
    op.add_column(
        "sessions", sa.Column("profile_snapshot", postgresql.JSONB(astext_type=sa.Text()), nullable=True)
    )
    op.add_column(
        "session_summaries",
        sa.Column("people_count", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "session_summaries",
        sa.Column("phone_seconds", sa.Float(), server_default="0", nullable=False),
    )
    op.add_column(
        "session_summaries",
        sa.Column("phone_episode_count", sa.Integer(), server_default="0", nullable=False),
    )


def downgrade() -> None:
    op.drop_column("session_summaries", "phone_episode_count")
    op.drop_column("session_summaries", "phone_seconds")
    op.drop_column("session_summaries", "people_count")
    op.drop_column("sessions", "profile_snapshot")
    op.drop_index("idx_phone_episodes_session_start", table_name="phone_episodes")
    op.drop_table("phone_episodes")
    op.drop_index("idx_person_events_session_person_time", table_name="person_events")
    op.drop_table("person_events")
