"""Fine-tune a CPU detector on external YOLO labels and compare its exported IR on held-out images."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from ultralytics.models.yolo.model import YOLO
from ultralytics.utils import ROOT as ULTRALYTICS_ROOT
from ultralytics.utils.downloads import safe_download

from backend.config import ROOT_DIR, Settings
from backend.core.types import BBox
from backend.objects.classes import class_mapping
from backend.objects.detector import RECOMMENDED_MODEL, RECOMMENDED_SIZE

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def external(path: Path) -> Path:
    path = path.resolve()
    if any(part.casefold() in {"sample_videos", "oep", "oep database"} for part in path.parts):
        raise ValueError(f"Evaluation-only input: {path}")
    return path


def image_files(root: Path, entries: str | list[str]) -> list[Path]:
    images: set[Path] = set()
    for item in [entries] if isinstance(entries, str) else entries:
        path = external(root / item)
        if path.is_dir():
            images.update(external(p) for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        elif path.suffix.lower() == ".txt":
            images.update(
                external(path.parent / line.strip()) for line in path.read_text().splitlines() if line.strip()
            )
        else:
            images.add(path)
    if not images or any(not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES for p in images):
        raise ValueError("Dataset split must contain existing images")
    return sorted(images)


def dataset(data: Path, output: Path) -> tuple[Path, list[Path], dict[int, str]]:
    if str(data) == "coco8.yaml":
        root = ROOT_DIR / "data/external/coco8"
        if not root.is_dir():
            safe_download(
                "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip",
                dir=root.parent,
                delete=True,
            )
        raw = yaml.safe_load((ULTRALYTICS_ROOT / "cfg/datasets/coco8.yaml").read_text(encoding="utf-8"))
    else:
        data = external(data)
        if not data.is_file():
            raise FileNotFoundError(
                f"No external detector dataset at {data}. Supply --data path/to/data.yaml."
            )
        raw = yaml.safe_load(data.read_text(encoding="utf-8"))
        root = external(data.parent / (raw.get("path") or "."))
    names = raw["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(i): str(n) for i, n in names.items()}
    splits = {key: image_files(root, raw[key]) for key in ("train", "val", "test") if raw.get(key)}
    if not {"train", "val"}.issubset(splits):
        raise ValueError("YOLO data requires train and val splits")
    for key in ("val", "test"):
        if set(splits["train"]).intersection(splits.get(key, [])):
            raise ValueError(f"Training and {key} contain the same image")
    descriptor: dict[str, Any] = {"names": names}
    output.mkdir(parents=True, exist_ok=True)
    for key, images in splits.items():
        manifest = output / f"{key}.txt"
        manifest.write_text("\n".join(p.as_posix() for p in images) + "\n", encoding="utf-8")
        descriptor[key] = str(manifest.resolve())
    normalized = output / "dataset.yaml"
    normalized.write_text(yaml.safe_dump(descriptor), encoding="utf-8")
    return normalized, splits.get("test", splits["val"]), names


def read_boxes(image: Path, names: dict[int, str]) -> list[tuple[str, BBox]]:
    parts = list(image.parts)
    indices = [i for i, p in enumerate(parts) if p.casefold() == "images"]
    if indices:
        parts[indices[-1]] = "labels"
    labels = Path(*parts).with_suffix(".txt")
    result = []
    for line in labels.read_text().splitlines() if labels.is_file() else []:
        cls, x, y, w, h = map(float, line.split())
        result.append((names[int(cls)], BBox(x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return result


def evaluate(model: YOLO, images: Sequence[Path], names: dict[int, str], size: int) -> Counter[str]:
    counts: Counter[str] = Counter()
    aliases = class_mapping()
    vocabulary = {aliases.get(name, name): name for name in names.values()}
    for path in images:
        truth = read_boxes(path, names)
        counts["truth"] += len(truth)
        result = model.predict(str(path), device="cpu", imgsz=size, verbose=False, conf=0.25)[0]
        boxes = result.boxes
        if boxes is None:
            continue
        for cls, xy in zip(boxes.cls.tolist(), boxes.xyxyn.tolist(), strict=True):
            raw_name = result.names[int(cls)]
            name = raw_name if raw_name in names.values() else vocabulary.get(aliases.get(raw_name, raw_name))
            if name is None:
                continue
            counts["predicted"] += 1
            box = BBox(*xy)
            matches = [(box.iou(other), i) for i, (label, other) in enumerate(truth) if label == name]
            if matches:
                overlap, index = max(matches)
                if overlap >= 0.5:
                    truth.pop(index)
                    counts["matched"] += 1
    if not counts["truth"]:
        raise ValueError("Held-out images have no detection labels")
    return counts


def finetune(data: Path, output: Path, weights: Path, epochs: int, size: int) -> Path:
    normalized, heldout, names = dataset(data, output)
    if not weights.is_file():
        raise FileNotFoundError(f"Missing base weights {weights}. Run scripts/download_models.py.")
    base = YOLO(str(weights), task="detect")
    before = evaluate(base, heldout, names, size)
    base.train(
        data=str(normalized),
        epochs=epochs,
        imgsz=size,
        batch=2,
        device="cpu",
        workers=0,
        project=str(output.resolve()),
        name="fit",
        plots=False,
        amp=False,
        optimizer="AdamW",
    )
    # Use the final fixed-epoch checkpoint. The val split can then serve as a held-out comparison on COCO8.
    from ultralytics.engine.trainer import BaseTrainer

    trainer: BaseTrainer = vars(base)["trainer"]
    checkpoint = Path(trainer.last)
    exported = Path(YOLO(str(checkpoint)).export(format="openvino", imgsz=size, half=True, device="cpu"))
    after = evaluate(YOLO(str(exported), task="detect"), heldout, names, size)
    lines = [
        "# Held-out detector comparison",
        "",
        f"Dataset `{data.name}`, base `{weights.name}`, "
        f"{epochs} CPU epoch(s), {len(heldout)} held-out images, input {size} px.",
        "Class names are aligned before scoring. Matches use confidence ≥ 0.25 and one-to-one IoU ≥ 0.5.",
        "",
        "| Model | Ground truth | Predictions | Matched | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, counts in (("Base", before), ("Fine-tuned OpenVINO", after)):
        tp = counts["matched"]
        lines.append(
            f"| {label} | {counts['truth']} | {counts['predicted']} | {tp} | "
            f"{tp / max(1, counts['predicted']):.2%} | {tp / counts['truth']:.2%} |"
        )
    report = output / "comparison.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=RECOMMENDED_SIZE)
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT_DIR / "models/finetunes" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f"),
    )
    args = parser.parse_args()
    try:
        settings = Settings()
        print(
            finetune(
                args.data,
                args.out,
                args.weights or settings.models_dir / f"{RECOMMENDED_MODEL}.pt",
                args.epochs,
                args.imgsz,
            )
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
