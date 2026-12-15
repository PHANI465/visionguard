"""Identify the perception implementation, settings, libraries and model files behind cached data."""

import functools
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from backend.config import Settings

_CHUNK_BYTES = 1 << 20
# Inference libraries whose upgrade can change perception output while no repo file changes
# (torch, torchvision and openvino run under ultralytics: NMS and the OpenVINO detector).
_LIBRARIES = (
    "mediapipe",
    "onnxruntime",
    "opencv-contrib-python",
    "openvino",
    "torch",
    "torchvision",
    "ultralytics",
)


def _library_versions() -> dict[str, str]:
    versions = {}
    for name in _LIBRARIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "absent"
    return versions


@functools.cache
def _content_digest(path: str, size: int, mtime_ns: int) -> str:
    """SHA-256 of a model file. Keyed on (path, size, mtime) so each file is hashed once per process.

    The fingerprint itself uses only the content, so a copied model directory (a worktree, a fresh
    clone, a redeploy) with new timestamps still matches its caches.
    """
    del size, mtime_ns  # cache key only
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    digest.update(json.dumps(_library_versions(), sort_keys=True).encode())
    backend = Path(__file__).resolve().parents[1]
    for package in _PACKAGES:
        for file in sorted((backend / package).glob("*")):
            if file.suffix in {".py", ".yaml"} and file != Path(__file__):
                digest.update(file.relative_to(backend).as_posix().encode())
                digest.update(file.read_bytes().replace(b"\r\n", b"\n"))  # checkout line endings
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
                digest.update(_content_digest(str(file), stat.st_size, stat.st_mtime_ns).encode())
    return digest.hexdigest()
