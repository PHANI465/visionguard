import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import prepare_detector_data
from scripts.detector_data import (
    COCO_IDS,
    COCO_NAMES,
    OI_TO_COCO,
    PERSON,
    PHONE,
    Box,
    label_path,
    read_boxes,
    read_dataset,
    read_oi_holdouts,
)
from scripts.prepare_detector_data import (
    CC_BY_4,
    PSEUDO_CONFIDENCE,
    Sample,
    balanced,
    coco_samples,
    flickr_id,
    handheld,
    license_url,
    merge_pseudo,
    oi_samples,
    prepare,
    select_coco_training,
    select_images,
    write_manifest,
    write_sample,
)


def test_coco_mapping_and_handheld() -> None:
    assert len(COCO_NAMES) == len(set(COCO_NAMES)) == 80
    assert OI_TO_COCO == {
        "Person": 0,
        "Man": 0,
        "Woman": 0,
        "Boy": 0,
        "Girl": 0,
        "Mobile phone": 67,
        "Book": 73,
        "Laptop": 63,
        "Television": 62,
        "Computer monitor": 62,
    }
    person = Box(PERSON, 0, 0, 0.5, 0.5)
    assert handheld([person, Box(PHONE, 0.4, 0.4, 0.9, 0.9)])
    assert not handheld([person, Box(PHONE, 0.5, 0.5, 0.9, 0.9)])


def test_pseudo_labels_add_new_instances_without_overlapping_human_boxes_or_adding_phones() -> None:
    human = [Box(PERSON, 0, 0, 0.5, 0.5), Box(PHONE, 0.3, 0.3, 0.4, 0.4)]
    another_person = Box(PERSON, 0.7, 0.7, 0.9, 0.9)
    laptop = Box(COCO_IDS["laptop"], 0.2, 0.2, 0.3, 0.3)
    predictions = [
        (Box(PERSON, 0, 0, 0.25, 0.5), 0.9),  # IoU exactly 0.5
        (Box(PHONE, 0.2, 0.2, 0.3, 0.3), 0.9),
        (Box(COCO_IDS["book"], 0.3, 0.3, 0.4, 0.4), PSEUDO_CONFIDENCE - 0.01),
        (Box(COCO_IDS["book"], 0, 0, 0.5, 0.5), 0.9),
        (laptop, PSEUDO_CONFIDENCE),
        (another_person, 0.9),
    ]
    assert merge_pseudo(human, predictions) == (laptop, another_person)
    assert not merge_pseudo([], [predictions[1]])


@pytest.mark.parametrize("variant", ["sample_videos", "OEP", "OEP database"])
def test_preparation_rejects_evaluation_data(tmp_path: Path, variant: str) -> None:
    with pytest.raises(ValueError, match="Evaluation-only"):
        prepare(tmp_path / variant, tmp_path / "weights.pt", "cpu", 42, 1, 1, 1, 1, 1)


def test_licenses_and_flickr_identity() -> None:
    assert license_url("http://creativecommons.org/licenses/by/2.0/") == (
        "https://creativecommons.org/licenses/by/2.0/"
    )
    assert license_url("https://creativecommons.org/publicdomain/zero/1.0/")
    assert not license_url("https://creativecommons.org/licenses/by-nc/2.0/")
    assert not license_url("https://unknown.org/licenses/by/2.0/")
    assert flickr_id("https://farm9.staticflickr.com/12345/87654321_hash_z.jpg") == "87654321"
    assert flickr_id("https://www.flickr.com/photos/xyz/87654321/") == "87654321"


def sample(image_id: str, cls: int = PHONE) -> Sample:
    return Sample(
        "oi",
        "train",
        image_id,
        f"https://example.test/{image_id}.jpg",
        f"https://www.flickr.com/photos/xyz/{image_id}/",
        CC_BY_4,
        "Author",
        "Photo",
        (Box(cls, 0.25, 0.25, 0.75, 0.75),),
    )


def test_manifest_records_source_credits_and_pseudo_boxes(tmp_path: Path) -> None:
    hand_labeled = sample("123456")
    pseudo = Box(COCO_IDS["book"], 0.2, 0.2, 0.4, 0.4)
    row = write_sample(tmp_path, hand_labeled, [pseudo])
    manifest = tmp_path / "attribution.jsonl"
    write_manifest(manifest, [row])
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["image_id"] == "123456"
    assert data["split"] == "train"
    assert data["author"] == "Author"
    assert data["source_url"] == hand_labeled.url
    assert data["original_url"] == hand_labeled.original
    assert data["image_license"] == data["annotation_license"] == CC_BY_4
    assert data["human_boxes"] == {"cell phone": 1}
    assert data["pseudo_boxes"] == {"book": 1}
    assert len(label_path(tmp_path / data["path"]).read_text(encoding="utf-8").splitlines()) == 2


def test_cached_selection_is_seeded_deduplicated_and_can_use_final_short_batch(tmp_path: Path) -> None:
    records = [sample("100001"), sample("100002"), sample("100003", COCO_IDS["book"])]
    ordered = list(balanced(records.copy(), 42))
    assert ordered == list(balanced(records.copy(), 42))
    for row, content in zip(ordered, (b"duplicate", b"duplicate", b"different"), strict=True):
        path = tmp_path / row.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    for _ in range(2):
        assert select_images(ordered, 10, tmp_path, set(), set()) == [ordered[0], ordered[2]]


def test_open_images_index_uses_handheld_boxes_and_metadata_licenses(tmp_path: Path) -> None:
    (tmp_path / "oi-classes.csv").write_text(
        "p,Person\nm,Man\nf,Mobile phone\nb,Book\nl,Laptop\nt,Television\n", encoding="utf-8"
    )
    (tmp_path / "oi-val-boxes.csv").write_text(
        "ImageID,LabelName,XMin,YMin,XMax,YMax,IsGroupOf,IsDepiction\n"
        "0001,p,0,0,1,1,0,0\n0001,m,0,0,0.99,0.99,0,0\n0001,f,0.2,0.2,0.3,0.3,0,0\n"
        "0002,f,0.2,0.2,0.3,0.3,0,0\n"
        "0003,p,0,0,1,1,0,0\n0003,f,0.2,0.2,0.3,0.3,0,0\n"
        "0004,p,0,0,1,1,0,0\n0004,f,0.2,0.2,0.3,0.3,0,1\n",
        encoding="utf-8",
    )
    (tmp_path / "oi-val-images.csv").write_text(
        "ImageID,License,OriginalLandingURL,OriginalURL,AuthorProfileURL,Author,Title\n"
        "0001,https://creativecommons.org/licenses/by/2.0/,https://example.test/1,,,An Author,A Photo\n"
        "0002,https://creativecommons.org/licenses/by/2.0/,https://example.test/2,,,,\n"
        "0003,https://creativecommons.org/licenses/by-nc/2.0/,https://example.test/3,,,,\n"
        "0004,https://creativecommons.org/licenses/by/2.0/,https://example.test/4,,,,\n",
        encoding="utf-8",
    )
    (chosen,) = oi_samples(tmp_path, "val", 42)
    assert chosen.image_id == "0001"
    assert chosen.author == "An Author"
    assert chosen.url.endswith("/validation/0001.jpg")
    assert {box.cls for box in chosen.boxes} == {PERSON, PHONE}
    assert len(chosen.boxes) == 2


def test_frozen_ids_are_disjoint_and_duplicate_is_rejected(tmp_path: Path) -> None:
    frozen = read_oi_holdouts()
    assert not set(frozen["val"]).intersection(frozen["test"])
    path = tmp_path / "duplicates.txt"
    duplicated = frozen["val"][0]
    path.write_text(f"val {duplicated}\ntest {duplicated}\n", encoding="ascii")
    with pytest.raises(ValueError, match="duplicate frozen Open Images ID"):
        read_oi_holdouts(path)


def test_reserved_images_require_all_phone_and_person_sources_to_be_manual(tmp_path: Path) -> None:
    (tmp_path / "oi-classes.csv").write_text(
        "p,Person\nm,Man\nf,Mobile phone\nb,Book\nl,Laptop\nt,Television\n", encoding="utf-8"
    )
    (tmp_path / "oi-train-boxes.csv").write_text(
        "ImageID,Source,LabelName,XMin,YMin,XMax,YMax,IsGroupOf,IsDepiction\n"
        "0001,xclick,p,0,0,1,1,0,0\n0001,xclick,f,0.2,0.2,0.3,0.3,0,0\n"
        "0001,activemil,b,0.2,0.2,0.3,0.3,0,0\n"
        "0002,xclick,p,0,0,1,1,0,0\n0002,xclick,f,0.2,0.2,0.3,0.3,0,0\n"
        "0002,activemil,m,0,0,0.1,0.1,1,0\n"
        "0003,xclick,p,0,0,1,1,0,0\n0003,activemil,f,0.2,0.2,0.3,0.3,0,0\n",
        encoding="utf-8",
    )
    (tmp_path / "oi-train-images.csv").write_text(
        "ImageID,License,OriginalLandingURL,OriginalURL,AuthorProfileURL,Author,Title\n"
        + "".join(
            f"000{i},https://creativecommons.org/licenses/by/2.0/,https://example.test/{i},,,,\n"
            for i in range(1, 4)
        ),
        encoding="utf-8",
    )
    assert {s.image_id for s in oi_samples(tmp_path, "train", 42)} == {"0001", "0003"}
    (chosen,) = oi_samples(tmp_path, "train", 42, manual_ids={"0001", "0002", "0003"})
    assert chosen.image_id == "0001"
    assert chosen.source_split == "train"


def test_coco_retention_is_reserved_before_default_four_to_one_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_download(url: str, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(url.encode())
        return path

    monkeypatch.setattr(prepare_detector_data, "download", fake_download)
    candidates = [replace(sample(str(i)), source="coco", source_split="train2017") for i in range(10)]
    held_out, replay = select_coco_training(
        iter(candidates), 2, None, tmp_path, set(), set(), retention_count=2
    )
    assert [s.image_id for s in held_out] == ["0", "1"]
    assert {s.split for s in held_out} == {"coco_val"}
    assert [s.image_id for s in replay] == [str(i) for i in range(2, 10)]
    assert {s.split for s in replay} == {"train"}


def test_coco_replay_keeps_original_classes_and_filters_unlicensed_images(tmp_path: Path) -> None:
    images = [
        {
            "id": i,
            "license": i,
            "width": 100,
            "height": 100,
            "file_name": f"{i}.jpg",
            "flickr_url": f"https://farm1.staticflickr.com/123/99999{i}_hash.jpg",
        }
        for i in (1, 2)
    ]
    annotations = {
        "licenses": [{"id": 1, "url": CC_BY_4}, {"id": 2, "url": "https://example.test/research"}],
        "categories": [{"id": 1, "name": "person"}, {"id": 17, "name": "cat"}],
        "images": images,
        "annotations": [
            {"image_id": i, "category_id": category, "bbox": [10, 20, 50, 60], "iscrowd": 0}
            for i in (1, 2)
            for category in (1, 17)
        ],
    }
    with ZipFile(tmp_path / "coco-annotations.zip", "w") as archive:
        archive.writestr("annotations/instances_train2017.json", json.dumps(annotations))
    (chosen,) = coco_samples(tmp_path, "train2017", "train", 42)
    assert chosen.image_id == "1"
    assert chosen.image_license == CC_BY_4
    assert chosen.original.endswith("?id=999991")
    assert {box.cls for box in chosen.boxes} == {PERSON, COCO_IDS["cat"]}


def test_prepare_cli_reuses_cached_artifacts_and_keeps_holdouts_out_of_replay(
    prepared_detector: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    offline_yolo: list[tuple[str, Path]],
) -> None:
    data, weights = prepared_detector
    splits = read_dataset(data, ("train", "val", "test", "coco_val", "coco_test"))
    oi_train = [path for path in splits["train"] if path.name.startswith("oi_")]
    assert [path.name for path in oi_train] == ["oi_0000000000000005.jpg"]
    assert sorted(box.cls for box in read_boxes(oi_train[0])) == [PERSON, PERSON, PHONE]
    assert {path.stem for path in splits["val"]} == {"oi_0000000000000001", "oi_0000000000000003"}
    assert {path.stem for path in splits["test"]} == {"oi_0000000000000002", "oi_0000000000000004"}
    assert len(splits["train"]) == 5
    assert len(splits["coco_val"]) == 2
    assert set(path.name for path in splits["coco_val"]).isdisjoint(path.name for path in splits["train"])
    manifest = data.with_name("attribution.jsonl")
    before = manifest.read_bytes()
    monkeypatch.setattr(prepare_detector_data, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_detector_data",
            "--root",
            str(data.parent.parent),
            "--weights",
            str(weights),
            "--device",
            "0",
            "--oi-train",
            "2",
            "--coco-test",
            "1",
        ],
    )
    prepare_detector_data.main()
    assert manifest.read_bytes() == before
    assert offline_yolo.count(("pseudo", weights)) == 1
