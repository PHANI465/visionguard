"""Fetch versioned upstream weights, export locally, and exercise each CPU runtime."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from urllib.request import urlopen

from ultralytics import YOLO

from backend.config import ROOT_DIR, Settings
from backend.core.testing import make_frame
from backend.gaze.face import MediaPipeFaceBackend
from backend.objects.detector import YoloObjectDetector
from backend.pose.backend import MediaPipePoseBackend

GOOGLE = "https://storage.googleapis.com/mediapipe-models"
YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"
README = """# Perception model weights

Run `uv run python scripts/download_models.py` from the worktree. Add `--only pose`, `--only face`, or `--only objects` to prepare one family. Existing models are loaded and checked. CPU exports use the configured object image size.

| Files | Publisher and source | License information |
| --- | --- | --- |
| `pose_landmarker_{lite,full,heavy}.task` | Google MediaPipe [Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models), float16 revision 1 | [MediaPipe Apache-2.0 license](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE), see model cards on the publisher page for asset terms |
| `face_landmarker.task` | Google MediaPipe [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker#models), float16 revision 1 | [MediaPipe Apache-2.0 license](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE), see component model cards on the publisher page |
| `yolov8n.pt`, `yolov8n.onnx`, `yolov8n_openvino_model/` | Ultralytics [v8.3.0 assets](https://github.com/ultralytics/assets/releases/tag/v8.3.0), COCO pretrained, ONNX and OpenVINO exports built locally | [Ultralytics AGPL-3.0 or enterprise license](https://www.ultralytics.com/license) |
"""


def download(path: Path, url: str) -> None:
    if path.is_file():
        return
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        print(f"Downloading {path.name}", flush=True)
        with urlopen(url, timeout=90) as response, staged.open("wb") as output:
            shutil.copyfileobj(response, output)
        staged.replace(path)


def prepare_objects(settings: Settings) -> None:
    weights = settings.models_dir / "yolov8n.pt"
    download(weights, YOLO_URL)
    for fmt, name in (("openvino", "yolov8n_openvino_model"), ("onnx", "yolov8n.onnx")):
        destination = weights.parent / name
        if not destination.exists():
            with TemporaryDirectory(dir=weights.parent) as temp:
                staged = Path(temp) / weights.name
                shutil.copyfile(weights, staged)
                exported = YOLO(str(staged)).export(format=fmt, imgsz=settings.object_imgsz,
                                                     device="cpu", simplify=False)
                Path(exported).replace(destination)
    for backend in ("torch", "openvino", "onnx"):
        config = settings.model_copy(update={"object_backend": backend, "object_model": "yolov8n"})
        with closing(YoloObjectDetector(config)) as detector:
            detector.detect(make_frame())
        print(f"Verified {backend}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("pose", "face", "objects"))
    only = parser.parse_args().only
    settings = Settings()
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    (ROOT_DIR / "models" / "README.md").write_text(README, encoding="utf-8")
    if only in (None, "pose"):
        variants: tuple[Literal["lite", "full", "heavy"], ...] = ("lite", "full", "heavy")
        for variant in variants:
            name = f"pose_landmarker_{variant}"
            download(settings.models_dir / f"{name}.task", f"{GOOGLE}/pose_landmarker/{name}/float16/1/{name}.task")
            with closing(MediaPipePoseBackend(settings.model_copy(update={"pose_model": variant}))) as pose:
                pose.detect(make_frame())
            print(f"Verified {name}", flush=True)
    if only in (None, "face"):
        download(settings.models_dir / "face_landmarker.task",
                 f"{GOOGLE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task")
        with closing(MediaPipeFaceBackend(settings)) as face:
            face.detect(make_frame())
        print("Verified face_landmarker", flush=True)
    if only in (None, "objects"):
        prepare_objects(settings)


if __name__ == "__main__":
    main()
