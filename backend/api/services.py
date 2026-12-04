"""DB-backed config shared by routers, the lifespan and workers."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.anomaly.profiles import load_builtin_profiles
from backend.api.schemas import RetentionConfig
from backend.config import Settings
from backend.core.rules import RuleProfile
from backend.db.models import AppSetting, RulesProfileRow

RETENTION_KEY = "retention"


async def seed_builtin_profiles(db: AsyncSession, rules_dir: Path) -> list[str]:
    """Insert built-in profiles that are missing (never overwrites admin edits)."""
    existing = set((await db.execute(select(RulesProfileRow.name))).scalars())
    added = []
    for name, profile in load_builtin_profiles(rules_dir).items():
        if name not in existing:
            db.add(
                RulesProfileRow(
                    name=name,
                    description=profile.description,
                    definition=profile.model_dump(mode="json"),
                    is_builtin=True,
                )
            )
            added.append(name)
    await db.commit()
    return added


async def get_profile(db: AsyncSession, name: str) -> RuleProfile | None:
    row = (await db.execute(select(RulesProfileRow).where(RulesProfileRow.name == name))).scalar_one_or_none()
    return RuleProfile.model_validate(row.definition) if row is not None else None


async def get_retention(db: AsyncSession, settings: Settings) -> RetentionConfig:
    row = await db.get(AppSetting, RETENTION_KEY)
    if row is not None:
        return RetentionConfig.model_validate(row.value)
    return RetentionConfig(
        retention_days=settings.retention_days,
        save_flagged_frames=settings.save_flagged_frames,
        blur_faces=settings.blur_faces_in_snapshots,
    )


async def put_retention(db: AsyncSession, config: RetentionConfig) -> None:
    row = await db.get(AppSetting, RETENTION_KEY)
    if row is None:
        db.add(AppSetting(key=RETENTION_KEY, value=config.model_dump()))
    else:
        row.value = config.model_dump()
    await db.commit()


def apply_retention(settings: Settings, config: RetentionConfig) -> Settings:
    """Settings copy reflecting the runtime privacy config (used for new pipeline sessions)."""
    return settings.model_copy(
        update={
            "retention_days": config.retention_days,
            "save_flagged_frames": config.save_flagged_frames,
            "blur_faces_in_snapshots": config.blur_faces,
        }
    )
