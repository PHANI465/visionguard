"""Liveness and readiness (outside /api/v1)."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.api.deps import StateDep
from backend.config import Settings

router = APIRouter(tags=["health"])


def model_files(settings: Settings) -> dict[str, bool]:
    root = settings.models_dir
    base = settings.object_model
    objects = any((root / name).exists() for name in (f"{base}_openvino_model", f"{base}.onnx", f"{base}.pt"))
    return {
        "pose": (root / f"pose_landmarker_{settings.pose_model}.task").is_file(),
        "face": (root / "face_landmarker.task").is_file(),
        "objects": objects,
    }


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(state: StateDep) -> JSONResponse:
    db_ok = redis_ok = True
    try:
        async with state.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except (SQLAlchemyError, OSError):
        db_ok = False
    try:
        await state.redis.ping()
    except (RedisError, OSError):
        redis_ok = False
    models = model_files(state.settings)
    ready = db_ok and redis_ok and all(models.values())
    body = {
        "status": "ok" if ready else "degraded",
        "db": "ok" if db_ok else "error",
        "redis": "ok" if redis_ok else "error",
        "models": {k: "ok" if v else "missing" for k, v in models.items()},
    }
    return JSONResponse(body, status_code=200 if ready else 503)
