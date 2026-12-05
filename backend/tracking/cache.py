"""Identify the perception implementation, settings and model files behind cached data."""

import hashlib
import json
from pathlib import Path

from backend.config import Settings

_SETTINGS = {
    "target_fps",
    "frame_max_side",
    "pose_model",
    "pose_max_persons",
    "face_max_faces",
    "people_tracking_enabled",
    "max_tracked_people",
    "object_model",
    "object_backend",
    "object_confidence",
    "object_imgsz",
}
_PACKAGES = ("capture", "core", "gaze", "objects", "perception", "pose", "tracking")


def perception_fingerprint(settings: Settings) -> str:
    digest = hashlib.sha256(json.dumps(settings.model_dump(include=_SETTINGS), sort_keys=True).encode())
    backend = Path(__file__).resolve().parents[1]
    for package in _PACKAGES:
        for file in sorted((backend / package).glob("*")):
            if file.suffix in {".py", ".yaml"} and file != Path(__file__):
                digest.update(file.relative_to(backend).as_posix().encode())
                digest.update(file.read_bytes())
    model = settings.object_model
    models = settings.models_dir
    assets = (
        models / f"pose_landmarker_{settings.pose_model}.task",
        models / "face_landmarker.task",
        models / f"{model}_openvino_model",
        models / f"{model}.onnx",
        models / f"{model}.pt",
        models / "clip" / "camera-prompts.npy",
        models / "clip" / "vision_model_quantized.onnx",
        models / "clip" / "vision_model_fp16.onnx",
    )
    for asset in assets:
        digest.update(asset.relative_to(models).as_posix().encode())
        files = sorted(asset.rglob("*")) if asset.is_dir() else [asset]
        for file in files:
            if file.is_file():
                stat = file.stat()
                digest.update(file.relative_to(models).as_posix().encode())
                digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()
