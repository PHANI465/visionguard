import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import finetune_detector
from scripts.build_kaggle_notebook import NOTEBOOK, notebook_text
from scripts.detector_data import (
    BASE_WEIGHTS,
    OFFICIAL_OI_IMAGES,
    PHONE,
    ROOT,
    Box,
    check_disjoint,
    image_files,
    label_path,
    read_dataset,
)
from scripts.finetune_detector import (
    BUNDLE_FILES,
    OI_OFFICIAL,
    OI_RESERVED,
    Detections,
    Metric,
    Score,
    Trial,
    comparison,
    match,
    oi_partition,
    pack,
    select_retained_checkpoint,
    summarize,
    unpack,
)


def test_notebook_matches_sources() -> None:
    assert NOTEBOOK.read_text(encoding="utf-8") == notebook_text()


def test_holdout_checks_all_pairs_and_renamed_copies(tmp_path: Path) -> None:
    val = tmp_path / "val.jpg"
    test = tmp_path / "renamed.jpg"
    val.write_bytes(b"same image")
    test.write_bytes(val.read_bytes())
    with pytest.raises(ValueError, match="Split leakage between val and test"):
        check_disjoint({"val": [val], "test": [test]})


@pytest.mark.parametrize(
    "pair",
    [("train", "val"), ("train", "test"), ("val", "test"), ("train", "coco_val"), ("coco_val", "coco_test")],
)
@pytest.mark.parametrize("kind", ["image ID", "Flickr ID", "file hash"])
def test_split_leakage_by_independent_identity(tmp_path: Path, pair: tuple[str, str], kind: str) -> None:
    left, right = tmp_path / "left.jpg", tmp_path / "right.jpg"
    left.write_bytes(b"first image")
    right.write_bytes(b"first image" if kind == "file hash" else b"second image")
    identities = {
        left: ("oi-first", "111"),
        right: ("oi-first" if kind == "image ID" else "oi-second", "111" if kind == "Flickr ID" else "222"),
    }
    with pytest.raises(ValueError, match=rf"Split leakage between {pair[0]} and {pair[1]} by {kind}"):
        check_disjoint({pair[0]: [left], pair[1]: [right]}, identities)


def test_reserved_precision_is_marked_indicative(tmp_path: Path) -> None:
    output = tmp_path / "comparison.md"
    comparison(output, "A3", {OI_OFFICIAL: {}, OI_RESERVED: {}})
    official, reserved = output.read_text(encoding="utf-8").split(f"## {OI_RESERVED}")
    assert "Precision and AP50 are indicative" not in official
    assert "Precision and AP50 are indicative" in reserved


def test_official_test_membership_uses_upstream_split(tmp_path: Path) -> None:
    official = [tmp_path / f"official_{index}.jpg" for index in range(OFFICIAL_OI_IMAGES["test"])]
    reserved = tmp_path / "reserved.jpg"
    manifest = {image: {"source": "oi", "source_split": "test"} for image in official}
    manifest[reserved] = {"source": "oi", "source_split": "train"}
    assert oi_partition([reserved, *official], manifest, "test") == (official, [reserved])
    with pytest.raises(ValueError, match="complete official subset"):
        oi_partition([reserved, *official[1:]], manifest, "test")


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


def test_default_training_recipe() -> None:
    trial = Trial()
    assert (trial.optimizer, trial.lr0, trial.warmup_bias_lr) == ("AdamW", 0.0005, 0.0)
    assert (trial.epochs, trial.freeze) == (6, 10)


def test_checkpoint_selection_filters_retention_before_ranking_phone_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base, failed, first, best = (tmp_path / f"{name}.pt" for name in ("base", "failed", "first", "best"))
    retention = [tmp_path / "coco-val.jpg"]
    validation = [tmp_path / "oi-val.jpg"]
    calls: list[tuple[str, Path]] = []

    def evaluate(weights: Path, images: list[Path], size: int, device: str) -> Score:
        assert images == retention
        calls.append(("retention", weights))
        person = 0.78 if weights == failed else 0.79
        return {
            name: Metric(10, 10, 8, 0.8 if weights == base or name != "person" else person)
            for name in ("person", "book", "laptop", "tv")
        }

    def predict(weights: Path, images: list[Path], size: int, device: str) -> tuple[Counter[int], Detections]:
        assert images == validation
        calls.append(("phone", weights))
        return Counter({PHONE: 2}), {PHONE: [(0.9, True)] * (2 if weights == best else 1)}

    monkeypatch.setattr(finetune_detector, "evaluate", evaluate)
    monkeypatch.setattr(finetune_detector, "predict", predict)
    result, evidence = select_retained_checkpoint(
        base, [failed, first, best], retention, validation, 480, "0"
    )
    assert result == best
    assert evidence["epochs"][failed.name]["retained"] is False
    assert calls == [
        ("retention", base),
        ("retention", failed),
        ("retention", first),
        ("phone", first),
        ("retention", best),
        ("phone", best),
    ]
    rejected, _ = select_retained_checkpoint(base, [failed], retention, validation, 480, "0")
    assert rejected is None
    assert calls[-1] == ("retention", failed)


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
def test_one_epoch_coco8_zip_and_export(tmp_path: Path) -> None:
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
    output = tmp_path / "export"
    subprocess.run(
        [
            *command,
            "--from-run",
            str(bundle),
            "--out",
            str(output),
        ],
        check=True,
        cwd=ROOT,
    )
    assert "Fine-tuned OpenVINO INT8" in (output / "int8-comparison.md").read_text(encoding="utf-8")
    assert list(output.glob("*_openvino_model/*.xml"))
    assert list(output.glob("*_openvino_model/*.bin"))
