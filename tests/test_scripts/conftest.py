"""Small offline inputs for exercising the detector commands end to end."""

import io
import json
import sys
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import finetune_detector, prepare_detector_data
from scripts.detector_data import COCO_NAMES, PERSON, PHONE, Box, read_boxes, read_dataset, read_oi_holdouts
from scripts.prepare_detector_data import CC_BY_4


@pytest.fixture
def offline_yolo(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Path]]:
    """Stand in for the ML library only, keeping split parsing, files and bundle handling real."""
    calls: list[tuple[str, Path]] = []
    names = dict(enumerate(COCO_NAMES))

    class Detector:
        def __init__(self, weights: str, task: str) -> None:
            self.weights = Path(weights)
            self.names = names
            assert task == "detect"

        def train(self, *, data: str, project: str, name: str, epochs: int, **options: object) -> None:
            calls.append(("train", self.weights))
            assert options["workers"] == 0
            assert options["optimizer"] == "AdamW"
            assert options["lr0"] == 0.0005
            assert options["warmup_bias_lr"] == 0
            splits = read_dataset(Path(data), ("train", "val"))
            assert all(image.parent.name == "train" for image in splits["train"])
            assert all(image.parent.name == "val" for image in splits["val"])
            fit = Path(project) / name
            directory = fit / "weights"
            directory.mkdir(parents=True)
            (directory / "best.pt").write_bytes(b"trainer-native best")
            (directory / "last.pt").write_bytes(b"last checkpoint")
            for epoch in range(epochs):
                (directory / f"epoch{epoch}.pt").write_bytes(f"epoch {epoch}".encode())
            (fit / "results.csv").write_text(
                "epoch,time\n" + "".join(f"{i + 1},{i + 1}.5\n" for i in range(epochs)), encoding="ascii"
            )
            self.trainer = SimpleNamespace(save_dir=fit)

        def predict(self, source: str | list[str], **options: object) -> list[SimpleNamespace]:
            if isinstance(source, list):
                calls.append(("pseudo", self.weights))
                assert options["conf"] == 0.5
                proposals = [
                    Box(PERSON, 0, 0, 0.5, 0.5),
                    Box(PERSON, 0.7, 0.7, 0.9, 0.9),
                    Box(PHONE, 0.6, 0.6, 0.7, 0.7),
                ]
                return [prediction(proposals) for _ in source]
            calls.append(("predict", self.weights))
            if self.weights.is_dir():
                # The temporary exporter directory must already be gone from the inference path.
                assert (self.weights / "best.bin").is_file()
                assert (self.weights.parent / "bundle.sha256").is_file()
            return [prediction(read_boxes(Path(source)))]

        def export(self, *, data: str, **options: object) -> str:
            calls.append(("export", self.weights))
            assert options["format"] == "openvino"
            assert options["int8"] is True
            assert options["device"] == "cpu"
            assert options["workers"] == 0
            assert options["split"] == "val"
            assert read_dataset(Path(data), ("val",))["val"]
            ir = self.weights.parent / "best_int8_openvino_model"
            ir.mkdir()
            (ir / "best.xml").write_text("<net/>", encoding="ascii")
            (ir / "best.bin").write_bytes(b"synthetic weights")
            return str(ir)

    def prediction(boxes: list[Box]) -> SimpleNamespace:
        return SimpleNamespace(
            boxes=SimpleNamespace(
                cls=SimpleNamespace(tolist=lambda: [box.cls for box in boxes]),
                xyxyn=SimpleNamespace(tolist=lambda: [[b.x1, b.y1, b.x2, b.y2] for b in boxes]),
                conf=SimpleNamespace(tolist=lambda: [0.9] * len(boxes)),
            ),
        )

    def unexpected_download(*args: object, **kwargs: object) -> None:
        pytest.fail("Offline test tried to download COCO8")

    for module_name, attributes in (
        ("ultralytics.models.yolo.model", {"YOLO": Detector}),
        ("ultralytics.engine.trainer", {"BaseTrainer": object}),
        ("ultralytics.utils.downloads", {"safe_download": unexpected_download}),
    ):
        module = ModuleType(module_name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, module_name, module)
    return calls


@pytest.fixture
def detector_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    root = tmp_path / "dataset"
    cache = root / "detector_downloads"
    cache.mkdir(parents=True)
    weights = tmp_path / "base.pt"
    weights.write_bytes(b"synthetic base checkpoint")
    (cache / "oi-classes.csv").write_text(
        "p,Person\nm,Man\nf,Mobile phone\nb,Book\nl,Laptop\nt,Television\n", encoding="ascii"
    )
    (cache / "held-outs.txt").write_text("val 0000000000000003\ntest 0000000000000004\n", encoding="ascii")

    for split, numbers in (("val", (1,)), ("test", (2,)), ("train", (3, 4, 5, 6))):
        ids = [f"{i:016x}" for i in numbers]
        boxes = [
            "ImageID,Source,LabelName,XMin,YMin,XMax,YMax,IsGroupOf,IsDepiction",
            *(
                line
                for image_id in ids
                for line in (
                    f"{image_id},xclick,p,0,0,0.5,0.5,0,0",
                    f"{image_id},xclick,f,0.2,0.2,0.3,0.3,0,0",
                )
            ),
        ]
        if split == "train":
            boxes.append("0000000000000006,xclick,m,0.5,0,1,0.5,1,0")
        credits = [
            "ImageID,License,OriginalLandingURL,OriginalURL,AuthorProfileURL,Author,Title",
            *(
                f"{image_id},{CC_BY_4},https://www.flickr.com/photos/oi/10000{image_id[-1]},,,Author,Photo"
                for image_id in ids
            ),
        ]
        (cache / f"oi-{split}-boxes.csv").write_text("\n".join(boxes) + "\n", encoding="ascii")
        (cache / f"oi-{split}-images.csv").write_text("\n".join(credits) + "\n", encoding="ascii")

    categories = ["person", "cell phone", "book", "laptop", "tv"]
    with ZipFile(cache / "coco-annotations.zip", "w") as archive:
        for subset, coco_ids in (("train2017", range(10, 16)), ("val2017", range(20, 21))):
            archive.writestr(
                f"annotations/instances_{subset}.json",
                json.dumps(
                    {
                        "categories": [{"id": index, "name": name} for index, name in enumerate(categories)],
                        "licenses": [{"id": 1, "url": CC_BY_4}],
                        "images": [
                            {
                                "id": i,
                                "license": 1,
                                "width": 100,
                                "height": 100,
                                "file_name": f"{i}.jpg",
                                "flickr_url": f"https://farm1.staticflickr.com/123/2000{i}_hash.jpg",
                            }
                            for i in coco_ids
                        ],
                        "annotations": [
                            {
                                "image_id": i,
                                "category_id": category,
                                "bbox": [category * 15, 10, 10, 10],
                                "iscrowd": 0,
                            }
                            for i in coco_ids
                            for category in range(len(categories))
                        ],
                    }
                ),
            )

    def open_fixture(url: str, *, timeout: int) -> io.BytesIO:
        assert url.endswith(".jpg")
        stream = io.BytesIO(url.encode())
        vars(stream)["headers"] = {"Content-Length": str(len(url))}
        return stream

    def frozen_ids() -> dict[str, list[str]]:
        return read_oi_holdouts(cache / "held-outs.txt")

    for module in (prepare_detector_data, finetune_detector):
        monkeypatch.setattr(module, "OFFICIAL_OI_IMAGES", {"val": 1, "test": 1})
        monkeypatch.setattr(module, "read_oi_holdouts", frozen_ids)
    monkeypatch.setattr(prepare_detector_data, "urlopen", open_fixture)
    monkeypatch.setattr(
        prepare_detector_data,
        "select_coco_training",
        partial(prepare_detector_data.select_coco_training, retention_count=2),
    )
    return root, weights


@pytest.fixture
def prepared_detector(
    detector_inputs: tuple[Path, Path], offline_yolo: list[tuple[str, Path]]
) -> tuple[Path, Path]:
    root, weights = detector_inputs
    data = prepare_detector_data.prepare(root, weights, "0", 42, 2, 4, 4, None, 1)
    return data, weights
