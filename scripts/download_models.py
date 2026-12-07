"""Fetch versioned upstream weights, export locally, and exercise each CPU runtime."""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from ultralytics.models.yolo.model import YOLO

from backend.audio import SAMPLE_RATE
from backend.audio.analyzer import YamnetAnalyzer
from backend.config import ROOT_DIR, Settings
from backend.core.testing import make_frame
from backend.gaze.face import MediaPipeFaceBackend
from backend.hands.backend import MediaPipeHandBackend
from backend.objects.detector import RECOMMENDED_MODEL, RECOMMENDED_SIZE, YoloObjectDetector
from backend.pose.backend import MediaPipePoseBackend

GOOGLE = "https://storage.googleapis.com/mediapipe-models"
YOLO_RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0"
CANDIDATES = ("yolov8n", "yolov8s", "yolo11n", "yolo11s")
README = """# Perception model weights

Prepare and verify the weights with `uv run python scripts/download_models.py`.
Use `--only pose`, `--only face`, `--only hands`, `--only audio`, or `--only objects` for one
model family.

* Google MediaPipe Pose Landmarker lite, full and heavy, float16 revision 1.
  [Source and model cards](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models)
* Google MediaPipe Face Landmarker, float16 revision 1.
  [Source and model cards](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker#models)
* Google MediaPipe Hand Landmarker, float16 revision 1.
  [Source and model cards](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models)
* Hand gestures: `hand_gestures.npz` is trained here, not downloaded:
  `uv run python scripts/train_gestures.py` (HaGRIDv2 landmarks, CC BY-SA 4.0,
  [hukenovs/hagrid](https://github.com/hukenovs/hagrid)). Without it the joint-angle rules run.
* YAMNet sound classifier (AudioSet, 521 classes), float32 revision 1, for sound monitoring.
  [Source and model card](https://ai.google.dev/edge/mediapipe/solutions/audio/audio_classifier#models)
* MediaPipe software uses Apache-2.0.
  [License](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE).
  See the upstream model cards for the individual components.
* Truncated phone and book recognition uses frozen CLIP ViT-B/32 text and image encoders.
  [MIT-licensed ONNX weights](https://huggingface.co/Xenova/clip-vit-base-patch32).
* Ultralytics YOLOv8s, 480 px INT8 OpenVINO, calibrated on COCO128. YOLOv8n remains available.
  The script derives ONNX and OpenVINO files from the same weights.
  [Original weights](https://github.com/ultralytics/assets/releases/tag/v8.3.0).
  [Ultralytics AGPL-3.0 and enterprise licenses](https://www.ultralytics.com/license).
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


FALLBACK_SIZE = 640  # yolov8n fallback exports; select them with OBJECT_MODEL=yolov8n OBJECT_IMGSZ=640


def prepare_objects(settings: Settings) -> None:
    weights = settings.models_dir / "yolov8n.pt"
    download(weights, f"{YOLO_RELEASE}/{weights.name}")
    for fmt, name in (("openvino", "yolov8n_openvino_model"), ("onnx", "yolov8n.onnx")):
        destination = weights.parent / name
        if not destination.exists():
            with TemporaryDirectory(dir=weights.parent) as temp:
                staged = Path(temp) / weights.name
                shutil.copyfile(weights, staged)
                exported = YOLO(str(staged)).export(
                    format=fmt, imgsz=FALLBACK_SIZE, device="cpu", simplify=False
                )
                Path(exported).replace(destination)
    for backend in ("torch", "openvino", "onnx"):
        config = settings.model_copy(
            update={"object_backend": backend, "object_model": "yolov8n", "object_imgsz": FALLBACK_SIZE}
        )
        with closing(YoloObjectDetector(config)) as detector:
            detector.detect(make_frame())
        print(f"Verified {backend}", flush=True)


CLIP_REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"


def prepare_region(directory: Path) -> None:
    from backend.objects.region import PATCH_PROMPTS, PROMPTS

    directory.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{CLIP_REVISION}"
    for asset in ("tokenizer.json", "onnx/text_model_quantized.onnx", "onnx/vision_model_quantized.onnx"):
        download(directory / Path(asset).name, f"{base}/{asset}")
    vocab = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    # The fixed English prompt words each have a complete end-of-word entry in CLIP's BPE vocabulary.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(directory / "text_model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
    )
    for vocabulary, filename in ((PROMPTS, "prompts.npy"), (PATCH_PROMPTS, "camera-prompts.npy")):
        embeddings = []
        for prompts in vocabulary:
            group = []
            for text in prompts:
                ids = [
                    vocab["<|startoftext|>"],
                    *(vocab[w + "</w>"] for w in text.split()),
                    vocab["<|endoftext|>"],
                ]
                vec = np.asarray(
                    session.run(
                        ["text_embeds"],
                        {"input_ids": np.array([ids], dtype=np.int64)},
                    )[0]
                ).ravel()
                group.append(vec / np.linalg.norm(vec))
            centroid = np.mean(group, axis=0)
            embeddings.append(centroid / np.linalg.norm(centroid))
        with TemporaryDirectory(dir=directory) as temp:
            staged = Path(temp) / filename
            np.save(staged, np.stack(embeddings))
            staged.replace(directory / staged.name)


def export_candidate(directory: Path, model: str, size: int, precision: str, calibration: str) -> Path:
    """Stage a shape-specific IR so a 480 run cannot silently load a 640 graph."""
    weights = directory / f"{model}.pt"
    download(weights, f"{YOLO_RELEASE}/{weights.name}")
    destination = directory / f"{model}_{size}_{precision}_openvino_model"
    if not destination.exists():
        with TemporaryDirectory(dir=directory) as temp:
            staged = Path(temp) / weights.name
            shutil.copyfile(weights, staged)
            exported = YOLO(str(staged)).export(
                format="openvino",
                imgsz=size,
                device="cpu",
                half=precision == "fp16",
                int8=precision == "int8",
                data=calibration,
                workers=0,
            )
            Path(exported).replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("pose", "face", "hands", "audio", "objects"))
    parser.add_argument(
        "--matrix", choices=("fp16", "int8"), help="export all detector candidates at 480 and 640"
    )
    parser.add_argument("--calibration", default="coco128.yaml", help="independent INT8 calibration dataset")
    args = parser.parse_args()
    only = args.only
    settings = Settings()
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    if args.matrix:
        for model in CANDIDATES:
            for size in (480, 640):
                print(
                    export_candidate(settings.models_dir, model, size, args.matrix, args.calibration),
                    flush=True,
                )
        return
    (ROOT_DIR / "models" / "README.md").write_text(README, encoding="utf-8")
    if only in (None, "pose"):
        variants: tuple[Literal["lite", "full", "heavy"], ...] = ("lite", "full", "heavy")
        for variant in variants:
            name = f"pose_landmarker_{variant}"
            download(
                settings.models_dir / f"{name}.task", f"{GOOGLE}/pose_landmarker/{name}/float16/1/{name}.task"
            )
            with closing(MediaPipePoseBackend(settings.model_copy(update={"pose_model": variant}))) as pose:
                pose.detect(make_frame())
            print(f"Verified {name}", flush=True)
    if only in (None, "face"):
        download(
            settings.models_dir / "face_landmarker.task",
            f"{GOOGLE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        )
        with closing(MediaPipeFaceBackend(settings)) as face:
            face.detect(make_frame())
        print("Verified face_landmarker", flush=True)
    if only in (None, "hands"):
        download(
            settings.models_dir / "hand_landmarker.task",
            f"{GOOGLE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        )
        with closing(MediaPipeHandBackend(settings)) as hands:
            hands.detect(make_frame())
        print("Verified hand_landmarker", flush=True)
    if only in (None, "audio"):
        download(
            settings.models_dir / "yamnet.tflite", f"{GOOGLE}/audio_classifier/yamnet/float32/1/yamnet.tflite"
        )
        with closing(YamnetAnalyzer(settings.models_dir / "yamnet.tflite")) as sound:
            window = sound.analyze(np.zeros(SAMPLE_RATE, dtype=np.float32), 1.0)
        if window.top != "Silence":
            raise SystemExit(f"YAMNet heard {window.top!r} in silence")
        print("Verified yamnet", flush=True)
    if only in (None, "objects"):
        prepare_region(settings.models_dir / "clip")
        prepare_objects(settings)
        default = export_candidate(
            settings.models_dir, RECOMMENDED_MODEL, RECOMMENDED_SIZE, "int8", args.calibration
        )
        if default.name != f"{settings.object_model}_openvino_model":
            raise SystemExit(f"Settings.object_model={settings.object_model!r} does not name {default.name}")
        with closing(YoloObjectDetector(settings)) as recommended:
            recommended.detect(make_frame())


if __name__ == "__main__":
    main()
