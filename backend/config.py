"""Central settings (env vars / .env). Every module reads config through get_settings().

Owned by the lead (stream D). Streams may *add* fields under their own section
comment; list additions in the final report.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- app
    env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    log_json: bool = False
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    public_base_url: str = "http://localhost:8000"

    # --- database / redis
    database_url: str = "postgresql+asyncpg://visionguard:visionguard@localhost:55432/visionguard"
    redis_url: str = "redis://localhost:6379/0"

    # --- auth
    jwt_secret: SecretStr = SecretStr("dev-only-change-me-dev-only-change-me")
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7
    allow_public_registration: bool = False
    rate_limit_per_minute: int = 120

    # --- storage
    data_dir: Path = ROOT_DIR / "data"
    models_dir: Path = ROOT_DIR / "models"
    snapshot_dir: Path = ROOT_DIR / "data" / "snapshots"
    upload_dir: Path = ROOT_DIR / "data" / "uploads"
    recording_dir: Path = ROOT_DIR / "data" / "recordings"  # opt-in session recordings (W4 P2)
    rules_dir: Path = ROOT_DIR / "data" / "rules"
    max_upload_mb: int = 2048

    # --- pipeline (streams A/B)
    target_fps: float = 5.0
    max_concurrent_sessions: int = 4
    frame_max_side: int = 960  # frames are downscaled so max(H, W) <= this before inference
    pose_model: Literal["lite", "full", "heavy"] = "full"
    pose_max_persons: int = 2
    face_max_faces: int = 2
    # W4 P3 hand landmarker (models/hand_landmarker.task). ~30-60 ms per frame on CPU, run
    # beside pose, face and objects. Two people's hands at most.
    hands_enabled: bool = True
    hand_max_hands: int = Field(default=4, ge=1, le=8)
    # The HaGRIDv2-trained gesture MLP (models/hand_gestures.npz, scripts/train_gestures.py);
    # off, or without the file, the joint-angle rules classify gestures.
    hand_gesture_model: bool = True
    # W4 P4: sound monitoring for sessions that ask for it (models/yamnet.tflite).
    audio_enabled: bool = True
    # D3: who runs the daily retention purge. "in_process": the API (dev, native runs);
    # "celery": Celery beat (prod compose); "off": only the admin endpoint.
    retention_scheduler: Literal["in_process", "celery", "off"] = "in_process"
    # W4 camera framing gate for live sources: a start check and a pause when the camera moves.
    framing_gate_enabled: bool = True
    # W3 people tracking (stream B3): persistent person IDs, re-ID, seats, phone episodes.
    # False = the B2 single-subject pipeline, unchanged. Extra people beyond the pose/face
    # limits above are tracked as boxes only.
    people_tracking_enabled: bool = True
    max_tracked_people: int = Field(default=6, ge=1, le=20)
    # Base name in models_dir; *_openvino_model/ preferred if present. The default is the
    # INT8 YOLOv8s IR exported at 480 px by scripts/download_models.py (A2 detector matrix).
    object_model: str = "yolov8s_480_int8"
    object_backend: Literal["auto", "openvino", "onnx", "torch"] = "auto"
    object_confidence: float = 0.35
    object_imgsz: int = 480  # must match the size the IR was exported at
    activity_window_frames: int = 30
    activity_stride_frames: int = 5
    activity_confidence_threshold: float = 0.6
    activity_model_path: Path | None = None  # None → heuristic only
    anomaly_threshold_low: float = 0.3
    anomaly_threshold_medium: float = 0.6
    anomaly_threshold_high: float = 0.8
    baseline_window_seconds: float = 60.0
    source_reconnect_max_attempts: int = 10
    event_queue_max_depth: int = 1000

    # --- model release
    # VG-03 (backend/model_release, docs/model-release/staging-and-rollback.md).
    # Opt-in staging release control: a staging state directory made by
    # `scripts/model_release.py bootstrap`. Set, every new session binds that environment's
    # active gesture release at perceptor construction, and fails to start if it cannot.
    # None (default): the gesture selection above is unchanged.
    release_staging_dir: Path | None = None

    # --- privacy / retention
    save_flagged_frames: bool = False
    blur_faces_in_snapshots: bool = True
    retention_days: int = 30

    # --- webhooks
    webhook_timeout_seconds: float = 5.0
    webhook_max_retries: int = 3
    webhook_allow_private_targets: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
