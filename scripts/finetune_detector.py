"""Train and package the COCO-80 handheld detector or export a returned run to INT8 OpenVINO."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.detector_data import (
    BASE_WEIGHTS,
    COCO_IDS,
    COCO_NAMES,
    COCO_RETENTION_SPLIT,
    IMAGE_SIZE,
    MAX_HELD_OUT,
    OFFICIAL_OI_IMAGES,
    ROOT,
    SEED,
    TARGET_CLASSES,
    Box,
    check_disjoint,
    digest,
    external,
    image_files,
    label_path,
    read_boxes,
    read_dataset,
    read_oi_holdouts,
    write_dataset,
)

EVAL_CONFIDENCE = 0.25
EVAL_IOU = 0.5
AP_CONFIDENCE_FLOOR = 0.001
NMS_IOU = 0.7
VALIDATION_CONFIDENCES = (EVAL_CONFIDENCE, 0.35, 0.45)
MAX_INT8_RECALL_LOSS = 0.02
INSTALL_STEM = "yolov8s_phone_480_int8"
BUNDLE_VERSION = 2
OI_EXPANDED = "Open Images expanded handheld test"
OI_OFFICIAL = "Open Images official handheld test"
OI_RESERVED = "Open Images reserved train hold-out test"
COCO_TEST = "COCO val2017 subset"
COCO8_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip"
TARGET_IDS = {COCO_IDS[name] for name in TARGET_CLASSES}
RETENTION_AP50_LOSS = {"person": 0.01, "book": 0.02, "laptop": 0.02, "tv": 0.02}


@dataclass(frozen=True)
class Trial:
    epochs: int = 6
    freeze: int = 10
    optimizer: str = "AdamW"
    lr0: float = 0.0005
    lrf: float = 0.1
    warmup_epochs: float = 1.0
    warmup_bias_lr: float = 0.0


@dataclass(frozen=True)
class Metric:
    truth: int
    predicted: int
    matched: int
    map50: float | None

    @property
    def precision(self) -> float | None:
        return self.matched / self.predicted if self.predicted else (0.0 if self.truth else None)

    @property
    def recall(self) -> float | None:
        return self.matched / self.truth if self.truth else None


Detections = dict[int, list[tuple[float, bool]]]
Score = dict[str, Metric]


def match(truth: Sequence[Box], predictions: Sequence[tuple[Box, float]]) -> Detections:
    unmatched: dict[int, list[Box]] = defaultdict(list)
    for box in truth:
        unmatched[box.cls].append(box)
    detections: Detections = defaultdict(list)
    for box, confidence in sorted(predictions, key=lambda pair: -pair[1]):
        options = unmatched[box.cls]
        overlap, index = max(((box.iou(other), i) for i, other in enumerate(options)), default=(0.0, -1))
        hit = overlap >= EVAL_IOU
        if hit:
            options.pop(index)
        detections[box.cls].append((confidence, hit))
    return detections


def summarize(rows: Sequence[tuple[float, bool]], truth: int, conf: float) -> Metric:
    relevant = [hit for score, hit in rows if score >= conf]
    if not truth:
        return Metric(0, len(relevant), 0, None)
    # Interpolated AP at the 101 COCO recall points, using all predictions above the AP floor.
    per_match = []
    hits = 0
    for rank, (_, hit) in enumerate(sorted(rows, key=lambda row: -row[0]), start=1):
        if hit:
            hits += 1
            per_match.append((hits / truth, hits / rank))
    ap = sum(max((p for recall, p in per_match if recall >= i / 100), default=0.0) for i in range(101)) / 101
    return Metric(truth, len(relevant), sum(relevant), ap)


def predict(
    weights: Path,
    images: Sequence[Path],
    size: int,
    device: str,
) -> tuple[Counter[int], Detections]:
    from ultralytics.models.yolo.model import YOLO

    model = YOLO(str(external(weights)), task="detect")
    if model.names != dict(enumerate(COCO_NAMES)):
        raise ValueError(f"{weights} does not use the COCO-80 vocabulary")
    counts: Counter[int] = Counter()
    detections: Detections = defaultdict(list)
    for path in images:
        (result,) = model.predict(
            str(external(path)),
            imgsz=size,
            device=device,
            rect=False,
            conf=AP_CONFIDENCE_FLOOR,
            iou=NMS_IOU,
            verbose=False,
        )
        truth = read_boxes(path)
        counts.update(box.cls for box in truth)
        boxes = result.boxes
        predicted = (
            []
            if boxes is None
            else [
                (Box(int(cls), *xy), conf)
                for cls, xy, conf in zip(
                    boxes.cls.tolist(), boxes.xyxyn.tolist(), boxes.conf.tolist(), strict=True
                )
                if int(cls) in TARGET_IDS
            ]
        )
        for cls, rows in match(truth, predicted).items():
            detections[cls].extend(rows)
    return counts, detections


def evaluate(weights: Path, images: Sequence[Path], size: int, device: str) -> Score:
    counts, rows = predict(weights, images, size, device)
    return {
        name: summarize(rows[cls], counts[cls], EVAL_CONFIDENCE)
        for name in TARGET_CLASSES
        for cls in (COCO_IDS[name],)
    }


def metric_dict(metric: Metric) -> dict[str, int | float | None]:
    return {**asdict(metric), "precision": metric.precision, "recall": metric.recall}


def comparison(output: Path, title: str, sections: dict[str, dict[str, Score]]) -> None:
    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2%}"

    record: dict[str, dict[str, dict[str, dict[str, int | float | None]]]] = {}
    lines = [
        f"# {title}",
        "",
        f"Precision and recall use confidence ≥ {EVAL_CONFIDENCE} and match IoU ≥ {EVAL_IOU}.",
        f"AP50 integrates the precision–recall curve down to confidence {AP_CONFIDENCE_FLOOR}.",
    ]
    for section, models in sections.items():
        record[section] = {}
        lines.extend(["", f"## {section}", ""])
        if section in {OI_EXPANDED, OI_RESERVED}:
            lines.extend(
                ["Precision and AP50 are indicative because Open Images train boxes are incomplete.", ""]
            )
        lines.extend(
            [
                "| Model | Class | Truth boxes | Predictions | Matches | Precision | Recall | AP50 |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, metrics in models.items():
            record[section][name] = {cls: metric_dict(value) for cls, value in metrics.items()}
            for cls, metric in metrics.items():
                lines.append(
                    f"| {name} | {cls} | {metric.truth} | {metric.predicted} | {metric.matched} | "
                    f"{pct(metric.precision)} | {pct(metric.recall)} | {pct(metric.map50)} |"
                )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def train_trial(
    weights: Path,
    output: Path,
    train: Sequence[Path],
    val: Sequence[Path],
    trial: Trial,
    device: str,
    size: int,
) -> tuple[Path, list[float]]:
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.models.yolo.model import YOLO

    descriptor = write_dataset(output, {"train": train, "val": val})
    model = YOLO(str(weights), task="detect")
    if model.names != dict(enumerate(COCO_NAMES)):
        raise ValueError("Base checkpoint must use the COCO-80 vocabulary")
    model.train(
        data=str(descriptor),
        **asdict(trial),
        imgsz=size,
        device=device,
        batch=2 if device == "cpu" else 16,
        workers=0,
        save_period=-1 if device == "cpu" else 1,
        project=str(output),
        name="fit",
        plots=False,
        amp=device != "cpu",
        seed=SEED,
        deterministic=True,
        mosaic=1.0,
        close_mosaic=0,
        translate=0.1,
    )
    trainer: BaseTrainer = vars(model)["trainer"]
    fit = Path(trainer.save_dir)
    with (fit / "results.csv").open(encoding="utf-8", newline="") as stream:
        elapsed = [float(row["time"]) for row in csv.DictReader(stream, skipinitialspace=True)]
    epoch_seconds = [end - start for start, end in zip([0.0, *elapsed[:-1]], elapsed, strict=True)]
    return fit, epoch_seconds


def f1(metric: Metric) -> float:
    denominator = metric.truth + metric.predicted
    return 2 * metric.matched / denominator if denominator else 0.0


def retention_ap50(score: Score) -> dict[str, float]:
    ap50 = {}
    for name in RETENTION_AP50_LOSS:
        value = score[name].map50
        if value is None:
            raise ValueError(f"COCO retention validation must include {name} ground truth")
        ap50[name] = value
    return ap50


def select_retained_checkpoint(
    weights: Path,
    checkpoints: Sequence[Path],
    retention: Sequence[Path],
    validation: Sequence[Path],
    size: int,
    device: str,
) -> tuple[Path | None, dict[str, Any]]:
    base = retention_ap50(evaluate(weights, retention, size, device))
    rows: dict[str, Any] = {}
    eligible: dict[Path, float] = {}
    phone = COCO_IDS["cell phone"]
    for checkpoint in checkpoints:
        ap50 = retention_ap50(evaluate(checkpoint, retention, size, device))
        losses = {name: base[name] - ap50[name] for name in base}
        passed = all(loss <= RETENTION_AP50_LOSS[name] + 1e-9 for name, loss in losses.items())
        row: dict[str, Any] = {"coco_ap50": ap50, "coco_ap50_loss": losses, "retained": passed}
        rows[checkpoint.name] = row
        if passed:
            counts, detections = predict(checkpoint, validation, size, device)
            if not counts[phone]:
                raise ValueError("Open Images validation split must contain human phone labels")
            metrics = [summarize(detections[phone], counts[phone], conf) for conf in VALIDATION_CONFIDENCES]
            row["validation"] = {
                str(conf): {**metric_dict(metric), "f1": f1(metric)}
                for conf, metric in zip(VALIDATION_CONFIDENCES, metrics, strict=True)
            }
            eligible[checkpoint] = row["validation"][str(EVAL_CONFIDENCE)]["f1"]
    selected = max(eligible, key=eligible.__getitem__) if eligible else None
    return selected, {"base_coco_ap50": base, "max_coco_ap50_loss": RETENTION_AP50_LOSS, "epochs": rows}


def manifest_summary(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for row in entries:
        key = f"{row['source']}/{row['split']}/{row.get('source_split', row['split'])}"
        group = summary.setdefault(key, {"images": 0, "human_boxes": Counter(), "pseudo_boxes": Counter()})
        group["images"] += 1
        for kind in ("human_boxes", "pseudo_boxes"):
            group[kind].update(row[kind])
    return summary


def read_manifest(root: Path) -> dict[Path, dict[str, Any]]:
    rows: dict[Path, dict[str, Any]] = {}
    for line in external(root / "attribution.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        path = external(root / row["path"])
        if not path.is_relative_to(root) or path in rows:
            raise ValueError(f"Unexpected or duplicate attribution path: {path}")
        rows[path] = row
    return rows


def verify_manifest(splits: dict[str, list[Path]], manifest: dict[Path, dict[str, Any]]) -> None:
    identities = {}
    for split, images in splits.items():
        for image in images:
            row = manifest.get(image)
            if row is None or row["split"] != split or not row["image_id"]:
                raise ValueError(f"Missing or incorrect {split} attribution: {image}")
            identities[image] = (row["image_id"], row["flickr_id"])
    check_disjoint(splits, identities)


def oi_partition(
    images: Sequence[Path],
    manifest: dict[Path, dict[str, Any]],
    split: str,
) -> tuple[list[Path], list[Path]]:
    official, reserved = [], []
    upstream = "validation" if split == "val" else "test"
    for image in images:
        row = manifest[image]
        if row["source"] == "oi" and row["source_split"] == upstream:
            official.append(image)
        elif row["source"] == "oi" and row["source_split"] == "train":
            reserved.append(image)
        else:
            raise ValueError(f"Unexpected Open Images {split} source: {image}")
    if len(official) != OFFICIAL_OI_IMAGES[split] or not reserved:
        raise ValueError(
            f"Open Images {split} must contain the complete official subset and frozen additions"
        )
    return official, reserved


def pack(
    output: Path,
    fit: Path,
    splits: dict[str, list[Path]],
    files: dict[str, Path],
    *,
    checkpoint: Path | None = None,
) -> Path:
    if any(not 1 <= len(splits[key]) <= MAX_HELD_OUT for key in ("val", "test")):
        raise ValueError(f"Bundle requires 1–{MAX_HELD_OUT} images in each of val and test")
    check_disjoint({key: splits[key] for key in ("val", "test")})
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        with ZipFile(staged, "w", ZIP_DEFLATED) as archive:
            for name, source in {
                "best.pt": checkpoint or fit / "weights/best.pt",
                "last.pt": fit / "weights/last.pt",
                "results.csv": fit / "results.csv",
                **files,
            }.items():
                archive.write(external(source), name)
            for split in ("val", "test"):
                for image in splits[split]:
                    archive.write(external(image), f"images/{split}/{image.name}")
                    archive.write(label_path(image), f"labels/{split}/{image.stem}.txt")
        staged.replace(output)
    return output


def coco8(root: Path) -> tuple[dict[str, list[Path]], list[dict[str, Any]]]:
    from ultralytics.utils.downloads import safe_download

    root = external(root)
    if not (root / "images/val").is_dir():
        root.parent.mkdir(parents=True, exist_ok=True)
        safe_download(COCO8_URL, dir=root.parent, delete=True)
    original_val = image_files(root, "images/val")
    splits = {
        "train": image_files(root, "images/train"),
        "val": original_val[::2],
        "test": original_val[1::2],
    }
    entries = []
    for split, images in splits.items():
        for image in images:
            entries.append(
                {
                    "source": "coco8-smoke",
                    "split": split,
                    "image_id": image.stem,
                    "path": f"images/{split}/{image.name}",
                    "source_url": COCO8_URL,
                    "image_license": "Smoke fixture; see original COCO image attribution",
                    "annotation_license": "https://creativecommons.org/licenses/by/4.0/",
                    "human_boxes": dict(Counter(COCO_NAMES[b.cls] for b in read_boxes(image))),
                    "pseudo_boxes": {},
                }
            )
    return splits, entries


def train_run(
    data: Path,
    weights: Path,
    output: Path,
    work: Path,
    device: str,
    size: int = IMAGE_SIZE,
) -> Path:
    data, weights, output, work = (external(path) for path in (data, weights, output, work))
    if not weights.is_file():
        raise FileNotFoundError(f"Missing base weights: {weights}")
    if work.exists() and any(work.iterdir()):
        raise ValueError(f"Training work directory must be empty: {work}")
    work.mkdir(parents=True, exist_ok=True)
    smoke = data.name == "coco8.yaml" and data == Path("coco8.yaml").resolve()
    tests: dict[str, list[Path]]
    official_val: list[Path] = []
    replay = 0
    selection: dict[str, Any] | None = None
    validation_confidence: float | None = None
    if smoke:
        if device != "cpu":
            raise ValueError("COCO8 smoke training must use the CPU")
        splits, entries = coco8(ROOT / "data/external/coco8")
        trial = Trial(epochs=1, freeze=0)
        check_disjoint(splits)
        display_name = "COCO8 smoke test"
        tests = {display_name: splits["test"]}
    else:
        if device == "cpu":
            raise ValueError(
                "Full detector training runs on Kaggle with a GPU. Use coco8.yaml for CPU smoke."
            )
        if size != IMAGE_SIZE:
            raise ValueError(f"The production detector input size must be {IMAGE_SIZE}")
        splits = read_dataset(data, ("train", "val", "test", COCO_RETENTION_SPLIT, "coco_test"))
        manifest = read_manifest(data.parent)
        verify_manifest(splits, manifest)
        if any(
            (manifest[image]["source"], manifest[image]["source_split"]) != ("coco", "train2017")
            for image in splits[COCO_RETENTION_SPLIT]
        ):
            raise ValueError("COCO retention validation must be reserved from train2017")
        frozen = read_oi_holdouts()
        official_val, reserved_val = oi_partition(splits["val"], manifest, "val")
        official_test, reserved_test = oi_partition(splits["test"], manifest, "test")
        for split, images in (("val", reserved_val), ("test", reserved_test)):
            if {manifest[image]["image_id"] for image in images} != set(frozen[split]):
                raise ValueError(f"Prepared Open Images {split} differs from the frozen IDs")
        entries = list(manifest.values())
        replay = sum(manifest[image]["source"] == "coco" for image in splits["train"])
        if not 0 < replay < len(splits["train"]):
            raise ValueError("The training split must include both Open Images and COCO replay")
        display_name = OI_EXPANDED
        tests = {
            OI_EXPANDED: splits["test"],
            OI_OFFICIAL: official_test,
            OI_RESERVED: reserved_test,
            COCO_TEST: splits["coco_test"],
        }
        trial = Trial()
    fit, timings = train_trial(weights, work / "trial-1", splits["train"], splits["val"], trial, device, size)
    checkpoint = fit / "weights/best.pt"
    if not smoke:
        checkpoints = [fit / "weights" / f"epoch{i}.pt" for i in range(len(timings))]
        if not checkpoints or any(not path.is_file() for path in checkpoints):
            raise ValueError("Missing per-epoch checkpoints for the COCO retention check")
        selected, selection = select_retained_checkpoint(
            weights,
            checkpoints,
            splits[COCO_RETENTION_SPLIT],
            splits["val"],
            size,
            device,
        )
        (work / "checkpoint-selection.json").write_text(
            json.dumps(selection, indent=2) + "\n", encoding="utf-8"
        )
        if selected is None:
            raise ValueError(
                "No checkpoint passed COCO retention. See checkpoint-selection.json in the work dir."
            )
        checkpoint = selected
        validation = selection["epochs"][checkpoint.name]["validation"]
        validation_confidence = float(max(validation, key=lambda conf: validation[conf]["f1"]))
        selection["selected_checkpoint"] = checkpoint.name
        selection["official_validation"] = metric_dict(
            evaluate(checkpoint, official_val, size, device)["cell phone"]
        )
    comparison(
        work / "comparison.md",
        "PyTorch detector comparison",
        {
            name: {
                "Base PyTorch": evaluate(weights, images, size, device),
                "Fine-tuned PyTorch": evaluate(checkpoint, images, size, device),
            }
            for name, images in tests.items()
        },
    )
    run = {
        "version": BUNDLE_VERSION,
        "smoke": smoke,
        "imgsz": size,
        "seed": SEED,
        "device": device,
        "base_sha256": digest(weights),
        "checkpoint_sha256": digest(checkpoint),
        "selected_trial": 1,
        "trials": [{**asdict(trial), "replay": replay, "epoch_seconds": timings}],
        "checkpoint_selection": selection,
        "test_section": display_name,
        "precision_gate_sections": [] if smoke else [OI_OFFICIAL, COCO_TEST],
        "validation_precision_indicative": not smoke,
        "dataset": manifest_summary(entries),
        "validation_confidence": validation_confidence,
    }
    (work / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    (work / "attribution.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in entries),
        encoding="utf-8",
    )
    return pack(
        output,
        fit,
        splits,
        {name: work / name for name in ("comparison.md", "comparison.json", "run.json", "attribution.jsonl")},
        checkpoint=checkpoint,
    )


BUNDLE_FILES = {
    "best.pt",
    "last.pt",
    "results.csv",
    "run.json",
    "comparison.md",
    "comparison.json",
    "attribution.jsonl",
}
BUNDLE_MEMBER = re.compile(
    r"(?:images/(?:val|test)/[0-9a-zA-Z_-]+\.jpg|"
    r"labels/(?:val|test)/[0-9a-zA-Z_-]+\.txt|trials/trial-[1-3]/results\.csv)"
)
MAX_BUNDLE_BYTES = 2 * 1024**3


def unpack(archive_path: Path, directory: Path) -> None:
    with ZipFile(external(archive_path)) as archive:
        files = archive.infolist()
        names = {item.filename for item in files}
        if (
            len(names) != len(files)
            or len({name.casefold() for name in names}) != len(files)
            or not names >= BUNDLE_FILES
            or any(name not in BUNDLE_FILES and not BUNDLE_MEMBER.fullmatch(name) for name in names)
            or sum(item.file_size for item in files) > MAX_BUNDLE_BYTES
        ):
            raise ValueError("Unexpected, duplicate, missing or oversized run bundle entries")
        for item in files:
            with archive.open(item) as source:
                path = external(directory / item.filename)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as output:
                    shutil.copyfileobj(source, output)


def install(weights: Path, ir: Path, models_dir: Path, size: int) -> None:
    models_dir = external(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    stem = INSTALL_STEM if size == IMAGE_SIZE else f"yolov8s_phone_{size}_int8"
    installed_pt = models_dir / "yolov8s_phone.pt"
    installed_ir = models_dir / f"{stem}_openvino_model"
    if installed_pt.exists() and digest(installed_pt) != digest(weights):
        raise ValueError(f"Model directory already contains different fine-tuned weights: {installed_pt}")
    if installed_ir.exists():
        if installed_pt.is_file() and list(installed_ir.glob("*.xml")) and list(installed_ir.glob("*.bin")):
            return
        raise ValueError(f"Incomplete detector installation at {installed_ir}")
    with TemporaryDirectory(dir=models_dir) as directory:
        staged = Path(directory)
        shutil.copy2(weights, staged / installed_pt.name)
        shutil.copytree(ir, staged / installed_ir.name)
        (staged / installed_pt.name).replace(installed_pt)
        (staged / installed_ir.name).rename(installed_ir)


def from_run(archive: Path, output: Path, models_dir: Path | None = None) -> Path:
    from ultralytics.models.yolo.model import YOLO

    output = external(output)
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = digest(archive)
    identity = output / "bundle.sha256"
    if identity.is_file():
        if identity.read_text(encoding="ascii").strip() != fingerprint:
            raise ValueError(f"Export directory belongs to another bundle: {output}")
    elif any(output.iterdir()):
        raise ValueError(f"Export directory must be empty for a new bundle: {output}")
    else:
        identity.write_text(fingerprint + "\n", encoding="ascii")
    with TemporaryDirectory(dir=output) as temporary:
        directory = Path(temporary)
        unpack(archive, directory)
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if (
            run["version"] not in {1, BUNDLE_VERSION}
            or digest(directory / "best.pt") != run["checkpoint_sha256"]
        ):
            raise ValueError("Unsupported bundle version or checkpoint checksum mismatch")
        if run["smoke"] and models_dir is not None and external(models_dir) == ROOT / "models":
            raise ValueError("Use an isolated --models-dir for smoke weights")
        size = int(run["imgsz"])
        if not run["smoke"] and size != IMAGE_SIZE:
            raise ValueError(f"A production bundle must use input size {IMAGE_SIZE}")
        splits = {split: image_files(directory, f"images/{split}") for split in ("val", "test")}
        if max(map(len, splits.values())) > MAX_HELD_OUT:
            raise ValueError("Bundled evaluation split exceeds the image cap")
        tests = {run["test_section"]: splits["test"]}
        if run["version"] == BUNDLE_VERSION and not run["smoke"]:
            manifest = read_manifest(directory)
            verify_manifest(splits, manifest)
            oi_partition(splits["val"], manifest, "val")
            official, reserved = oi_partition(splits["test"], manifest, "test")
            tests.update({OI_OFFICIAL: official, OI_RESERVED: reserved})
        else:
            if not run["smoke"] and any(len(splits[key]) != size for key, size in OFFICIAL_OI_IMAGES.items()):
                raise ValueError(
                    "Version 1 requires its original official Open Images validation and test sets"
                )
            check_disjoint(splits)
        # Ultralytics requires a train key even for export; leave its manifest empty.
        descriptor = write_dataset(directory, {"train": [], **splits})
        weights = directory / "best.pt"
        model = YOLO(str(weights), task="detect")
        if model.names != dict(enumerate(COCO_NAMES)):
            raise ValueError("Bundle checkpoint must use the COCO-80 vocabulary")
        ir = Path(
            model.export(
                format="openvino",
                imgsz=size,
                device="cpu",
                int8=True,
                half=False,
                data=str(descriptor),
                split="val",
                workers=0,
            )
        )
        # OpenVINO can keep the weights memory-mapped on Windows. Publish the complete IR before opening it.
        destination = output / ir.name
        if not destination.exists():
            ir.rename(destination)
        torch_scores = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
        comparisons = {
            name: {
                "Fine-tuned PyTorch (from bundle)": {
                    cls: Metric(**{key: score[key] for key in ("truth", "predicted", "matched", "map50")})
                    for cls, score in torch_scores[name]["Fine-tuned PyTorch"].items()
                },
                "Fine-tuned OpenVINO INT8": evaluate(destination, images, size, "cpu"),
            }
            for name, images in tests.items()
        }
        report = output / "int8-comparison.md"
        comparison(report, "CPU INT8 detector comparison", comparisons)
        with report.open("a", encoding="utf-8") as stream:
            for name, models in comparisons.items():
                pt_recall = models["Fine-tuned PyTorch (from bundle)"]["cell phone"].recall
                ir_recall = models["Fine-tuned OpenVINO INT8"]["cell phone"].recall
                if pt_recall is None or ir_recall is None:
                    stream.write(f"\n{name} has no phone boxes for the recall delta.\n")
                    continue
                loss = pt_recall - ir_recall
                if name == run["test_section"]:
                    status = "pass" if loss <= MAX_INT8_RECALL_LOSS + 1e-9 else "fail"
                    stream.write(
                        f"\n{name} phone recall loss {loss * 100:+.2f} points ({status}, limit 2 points).\n"
                    )
                else:
                    stream.write(f"\n{name} phone recall loss {loss * 100:+.2f} points.\n")
        if models_dir is not None:
            install(weights, destination, models_dir, size)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--data", type=Path, help="prepared data.yaml or coco8.yaml for the CPU smoke")
    mode.add_argument("--from-run", type=Path, help="returned Kaggle run zip")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / BASE_WEIGHTS)
    parser.add_argument("--out", type=Path, help="run ZIP for training; directory for --from-run")
    parser.add_argument("--work", type=Path, help="training work directory")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--install", action="store_true")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()
    stamp = ROOT / "models/finetunes" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
    if args.install and not args.from_run:
        parser.error("--install requires --from-run")
    try:
        if args.from_run:
            print(from_run(args.from_run, args.out or stamp, args.models_dir if args.install else None))
        else:
            print(
                train_run(
                    args.data,
                    args.weights,
                    args.out or stamp.with_suffix(".zip"),
                    args.work or stamp,
                    args.device,
                    args.imgsz,
                )
            )
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
