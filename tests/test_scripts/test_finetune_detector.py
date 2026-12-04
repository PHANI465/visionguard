import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.build_kaggle_notebook import NOTEBOOK, notebook_text
from scripts.detector_data import (
    BASE_WEIGHTS,
    ROOT,
    Box,
    check_disjoint,
    image_files,
    label_path,
    read_dataset,
)
from scripts.finetune_detector import BUNDLE_FILES, match, pack, summarize, unpack


def test_notebook_matches_sources() -> None:
    assert NOTEBOOK.read_text(encoding="utf-8") == notebook_text()


def test_holdout_checks_all_pairs_and_renamed_copies(tmp_path: Path) -> None:
    val = tmp_path / "val.jpg"
    test = tmp_path / "renamed.jpg"
    val.write_bytes(b"same image")
    test.write_bytes(val.read_bytes())
    with pytest.raises(ValueError, match="Split leakage between val and test"):
        check_disjoint({"val": [val], "test": [test]})


def test_missing_and_evaluation_only_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No external detector dataset"):
        read_dataset(tmp_path / "unavailable.yaml", ("train",))
    listing = tmp_path / "proxy.txt"
    listing.write_text("./SAMPLE_VIDEOS/frame.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Evaluation-only"):
        image_files(tmp_path, "proxy.txt")
    with pytest.raises(ValueError, match="Evaluation-only"):
        image_files(tmp_path, str(tmp_path / "oep/subject1"))


def test_per_class_metrics_use_one_match_and_include_low_confidence_in_ap() -> None:
    box = Box(67, 0, 0, 0.25, 0.25)
    second = Box(67, 0.5, 0.5, 0.75, 0.75)
    rows = match([box, second], [(box, 0.9), (box, 0.8), (second, 0.1)])
    metric = summarize(rows[67], 2, 0.25)
    assert metric.precision == metric.recall == 0.5
    assert metric.map50 == pytest.approx((51 + 50 * (2 / 3)) / 101)
    assert summarize(rows[67], 0, 0.25).recall is None


def test_bundle_round_trip_and_unexpected_entries(tmp_path: Path) -> None:
    source = tmp_path / "source"
    weights = source / "weights"
    weights.mkdir(parents=True)
    for name in ("best.pt", "last.pt"):
        (weights / name).write_bytes(name.encode())
    others = BUNDLE_FILES - {"best.pt", "last.pt"}
    for name in others:
        (source / name).write_bytes(name.encode())
    splits = {}
    for split in ("val", "test"):
        image = source / "images" / split / f"{split}.jpg"
        image.parent.mkdir(parents=True)
        image.write_bytes(split.encode())
        label = label_path(image)
        label.parent.mkdir(parents=True)
        label.write_bytes(b"67 0.5 0.5 0.5 0.5\n")
        splits[split] = [image]
    bundle = pack(tmp_path / "bundle.zip", source, splits, {name: source / name for name in others})
    unpack(bundle, tmp_path / "expanded")
    assert (tmp_path / "expanded/labels/test/test.txt").read_bytes().startswith(b"67")
    with ZipFile(bundle, "a") as archive:
        archive.writestr("../sample_videos/bad", "unexpected")
    with pytest.raises(ValueError, match="Unexpected"):
        unpack(bundle, tmp_path / "rejected")


@pytest.mark.models
@pytest.mark.timeout(300)
def test_one_epoch_coco8_export_and_install(tmp_path: Path) -> None:
    weights = ROOT / "models" / BASE_WEIGHTS
    bundle = tmp_path / "run.zip"
    command = [sys.executable, "-m", "scripts.finetune_detector"]
    subprocess.run(
        [
            *command,
            "--data",
            "coco8.yaml",
            "--weights",
            str(weights),
            "--work",
            str(tmp_path / "fit"),
            "--out",
            str(bundle),
            "--imgsz",
            "160",
        ],
        check=True,
        cwd=ROOT,
    )
    with ZipFile(bundle) as archive:
        run = json.loads(archive.read("run.json"))
        assert set(archive.namelist()) >= BUNDLE_FILES
        assert len(run["trials"][0]["epoch_seconds"]) == 1
        assert sum(name.startswith("images/val/") for name in archive.namelist()) == 2
        assert sum(name.startswith("images/test/") for name in archive.namelist()) == 2
    output, models = tmp_path / "export", tmp_path / "models"
    subprocess.run(
        [
            *command,
            "--from-run",
            str(bundle),
            "--install",
            "--models-dir",
            str(models),
            "--out",
            str(output),
        ],
        check=True,
        cwd=ROOT,
    )
    assert "Fine-tuned OpenVINO INT8" in (output / "int8-comparison.md").read_text(encoding="utf-8")
    assert (models / "yolov8s_phone.pt").exists()
    assert list(models.glob("yolov8s_phone_160_int8_openvino_model/*.xml"))
    assert list(models.glob("yolov8s_phone_160_int8_openvino_model/*.bin"))
