import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import build_kaggle_notebook, finetune_detector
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
    OI_EXPANDED,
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


def test_notebook_generator_writes_to_a_fresh_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "notebooks/finetune_detector.ipynb"
    monkeypatch.setattr(build_kaggle_notebook, "NOTEBOOK", output)
    build_kaggle_notebook.main()
    assert output.read_text(encoding="utf-8") == notebook_text()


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


def test_training_cli_bundles_retained_checkpoint_and_publishes_ir_before_inference(
    prepared_detector: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offline_yolo: list[tuple[str, Path]],
) -> None:
    data, weights = prepared_detector
    bundle = tmp_path / "run.zip"
    work = tmp_path / "work"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "finetune_detector",
            "--data",
            str(data),
            "--weights",
            str(weights),
            "--work",
            str(work),
            "--device",
            "0",
            "--out",
            str(bundle),
        ],
    )
    finetune_detector.main()
    with ZipFile(bundle) as archive:
        assert archive.read("best.pt") == b"epoch 0"
        assert archive.read("last.pt") == b"last checkpoint"
        assert set(archive.namelist()) >= finetune_detector.BUNDLE_FILES
        run = json.loads(archive.read("run.json"))
        assert run["checkpoint_selection"]["selected_checkpoint"] == "epoch0.pt"
        assert len(run["checkpoint_selection"]["epochs"]) == 6
        assert run["dataset"]["coco/coco_val/train2017"]["images"] == 2

    output = tmp_path / "export"
    monkeypatch.setattr(sys, "argv", ["finetune_detector", "--from-run", str(bundle), "--out", str(output)])
    finetune_detector.main()
    report = json.loads((output / "int8-comparison.json").read_text(encoding="utf-8"))
    assert set(report) == {OI_EXPANDED, OI_OFFICIAL, OI_RESERVED}
    published = output / "best_int8_openvino_model"
    assert (published / "best.xml").is_file()
    assert (published / "best.bin").read_bytes() == b"synthetic weights"
    assert [path for kind, path in offline_yolo if kind == "predict" and path.is_dir()] == [published] * 4
    assert {path.name for path in output.iterdir()} == {
        "bundle.sha256",
        "best_int8_openvino_model",
        "int8-comparison.md",
        "int8-comparison.json",
    }
    assert finetune_detector.from_run(bundle, output).is_file()


def test_offline_coco8_zip_keeps_calibration_and_test_images_disjoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offline_yolo: list[tuple[str, Path]],
) -> None:
    root = tmp_path / "data/external/coco8"
    for split, names in (("train", ["fit"]), ("val", ["calibration", "test"])):
        for name in names:
            image = root / "images" / split / f"{name}.jpg"
            label = label_path(image)
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(name.encode())
            label.write_text(f"{PHONE} 0.5 0.5 0.5 0.5\n", encoding="ascii")
    monkeypatch.setattr(finetune_detector, "ROOT", tmp_path)
    weights = tmp_path / "base.pt"
    weights.write_bytes(b"synthetic base")
    bundle = finetune_detector.train_run(
        Path("coco8.yaml"), weights, tmp_path / "smoke.zip", tmp_path / "fit", "cpu", 160
    )
    with ZipFile(bundle) as archive:
        assets = set(archive.namelist())
        assert "images/val/calibration.jpg" in assets
        assert "images/test/test.jpg" in assets
        assert "images/test/calibration.jpg" not in assets
        run = json.loads(archive.read("run.json"))
        assert run["smoke"] is True
        assert run["trials"][0]["epochs"] == 1
    report = finetune_detector.from_run(bundle, tmp_path / "export")
    assert "COCO8 smoke test phone recall loss +0.00 points" in report.read_text(encoding="utf-8")


def test_legacy_bundle_uses_only_official_images_and_keeps_output_bound_to_the_run(
    prepared_detector: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    data, weights = prepared_detector
    expanded = finetune_detector.train_run(data, weights, tmp_path / "expanded.zip", tmp_path / "fit", "0")
    official_images = {"oi_0000000000000001", "oi_0000000000000002"}
    legacy = tmp_path / "legacy.zip"
    with ZipFile(expanded) as source, ZipFile(legacy, "w") as target:
        for name in source.namelist():
            if name.startswith(("images/", "labels/")) and Path(name).stem not in official_images:
                continue
            if name == "run.json":
                run = json.loads(source.read(name))
                run.update(version=1, test_section=OI_OFFICIAL)
                target.writestr(name, json.dumps(run))
            else:
                target.writestr(name, source.read(name))

    output = tmp_path / "legacy-export"
    report = finetune_detector.from_run(legacy, output)
    sections = json.loads(report.with_suffix(".json").read_text(encoding="utf-8"))
    assert list(sections) == [OI_OFFICIAL]
    assert sections[OI_OFFICIAL]["Fine-tuned OpenVINO INT8"]["cell phone"]["truth"] == 1
    with pytest.raises(ValueError, match="belongs to another bundle"):
        finetune_detector.from_run(expanded, output)
    busy = tmp_path / "other-output"
    busy.mkdir()
    (busy / "unrelated.txt").write_text("keep", encoding="ascii")
    with pytest.raises(ValueError, match="must be empty"):
        finetune_detector.from_run(legacy, busy)


def test_failed_retention_writes_diagnostics_without_a_run_bundle(
    prepared_detector: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    offline_yolo: list[tuple[str, Path]],
) -> None:
    data, weights = prepared_detector
    work = tmp_path / "failed-fit"
    output = tmp_path / "failed.zip"
    original_evaluate = finetune_detector.evaluate

    def evaluate(checkpoint: Path, paths: list[Path], size: int, device: str) -> Score:
        assert all(path.parent.name == "coco_val" for path in paths)
        score = original_evaluate(checkpoint, paths, size, device)
        if checkpoint != weights:
            score["person"] = Metric(10, 0, 0, 0.0)
        return score

    monkeypatch.setattr(finetune_detector, "evaluate", evaluate)
    with pytest.raises(ValueError, match="No checkpoint passed COCO retention"):
        finetune_detector.train_run(data, weights, output, work, "0")
    evidence = json.loads((work / "checkpoint-selection.json").read_text(encoding="utf-8"))
    assert evidence["base_coco_ap50"]["person"] == 1.0
    assert len(evidence["epochs"]) == 6
    assert all(not row["retained"] for row in evidence["epochs"].values())
    assert not output.exists()


def test_train_cli_refuses_unavailable_weights_and_nonempty_workdir(
    prepared_detector: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data, weights = prepared_detector
    work = tmp_path / "existing-work"
    work.mkdir()
    previous = work / "results.csv"
    previous.write_text("previous run", encoding="ascii")
    with pytest.raises(ValueError, match="must be empty"):
        finetune_detector.train_run(data, weights, tmp_path / "run.zip", work, "0")
    assert previous.read_text(encoding="ascii") == "previous run"
    monkeypatch.setattr(
        sys, "argv", ["finetune_detector", "--data", str(data), "--weights", str(tmp_path / "absent.pt")]
    )
    with pytest.raises(SystemExit) as error:
        finetune_detector.main()
    assert error.value.code == 2
    assert "Missing base weights" in capsys.readouterr().err


def test_misclassified_or_missing_retention_attribution_cannot_reach_training(
    prepared_detector: tuple[Path, Path],
    tmp_path: Path,
    offline_yolo: list[tuple[str, Path]],
) -> None:
    data, weights = prepared_detector
    path = data.with_name("attribution.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    invalid = next(row for row in rows if row["split"] == "coco_val")
    invalid["source_split"] = "val2017"
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="reserved from train2017"):
        finetune_detector.train_run(data, weights, tmp_path / "first.zip", tmp_path / "first", "0")
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows if row is not invalid), encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or incorrect coco_val attribution"):
        finetune_detector.train_run(data, weights, tmp_path / "second.zip", tmp_path / "second", "0")
    path.write_text("".join(f"{json.dumps(row)}\n" for row in [*rows, invalid]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate attribution path"):
        finetune_detector.read_manifest(data.parent)
    assert all(kind != "train" for kind, _ in offline_yolo)


def test_returned_bundle_with_changed_checkpoint_does_not_reach_export(
    prepared_detector: tuple[Path, Path],
    tmp_path: Path,
    offline_yolo: list[tuple[str, Path]],
) -> None:
    data, weights = prepared_detector
    bundle = finetune_detector.train_run(data, weights, tmp_path / "original.zip", tmp_path / "fit", "0")
    amended = tmp_path / "amended.zip"
    with ZipFile(bundle) as source, ZipFile(amended, "w") as target:
        for name in source.namelist():
            target.writestr(name, b"different checkpoint" if name == "best.pt" else source.read(name))
    with pytest.raises(ValueError, match="checkpoint checksum mismatch"):
        finetune_detector.from_run(amended, tmp_path / "export")
    assert all(kind != "export" for kind, _ in offline_yolo)


def test_training_checks_frozen_membership_even_when_holdout_size_matches(
    prepared_detector: tuple[Path, Path],
    tmp_path: Path,
    offline_yolo: list[tuple[str, Path]],
) -> None:
    data, weights = prepared_detector
    path = data.with_name("attribution.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    reserved = next(row for row in rows if row["split"] == "val" and row["source_split"] == "train")
    reserved["image_id"] = "0000000000000999"
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the frozen IDs"):
        finetune_detector.train_run(data, weights, tmp_path / "rejected.zip", tmp_path / "fit", "0")
    assert all(kind != "train" for kind, _ in offline_yolo)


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
