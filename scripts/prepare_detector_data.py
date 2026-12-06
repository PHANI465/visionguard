"""Prepare a licensed handheld-phone dataset from Open Images V7 and COCO 2017 on Kaggle."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import urlopen
from zipfile import ZipFile

from scripts.detector_data import (
    COCO_IDS,
    COCO_NAMES,
    COCO_REPLAY_RATIO,
    COCO_RETENTION_IMAGES,
    COCO_RETENTION_SPLIT,
    IMAGE_SIZE,
    MAX_HELD_OUT,
    OFFICIAL_OI_IMAGES,
    OI_TO_COCO,
    PERSON,
    PHONE,
    ROOT,
    SEED,
    TARGET_CLASSES,
    Box,
    check_disjoint,
    digest,
    external,
    label_path,
    read_oi_holdouts,
    write_dataset,
)

OI = "https://storage.googleapis.com/openimages"
OI_BOXES = {
    "train": f"{OI}/v6/oidv6-train-annotations-bbox.csv",
    "val": f"{OI}/v5/validation-annotations-bbox.csv",
    "test": f"{OI}/v5/test-annotations-bbox.csv",
}
OI_SPLITS = {"train": "train", "val": "validation", "test": "test"}
COCO = "https://s3.amazonaws.com/images.cocodataset.org"
CC_BY_4 = "https://creativecommons.org/licenses/by/4.0/"
PSEUDO_CONFIDENCE = 0.5
PSEUDO_HUMAN_IOU = 0.5
DUPLICATE_BOX_IOU = 0.9
PSEUDO_BATCH = 16
DOWNLOAD_THREADS = 8


@dataclass(frozen=True)
class Sample:
    source: str
    split: str
    image_id: str
    url: str
    original: str
    image_license: str
    author: str
    title: str
    boxes: tuple[Box, ...]
    source_split: str = ""

    @property
    def path(self) -> Path:
        return Path("images") / self.split / f"{self.source}_{self.image_id}.jpg"


@dataclass(frozen=True)
class Attribution:
    source: str
    split: str
    source_split: str
    image_id: str
    flickr_id: str | None
    path: str
    source_url: str
    original_url: str
    author: str
    title: str
    image_license: str
    annotation_license: str
    human_boxes: dict[str, int]
    pseudo_boxes: dict[str, int]


def license_url(value: str) -> str | None:
    url = urlparse(value.strip())
    if url.scheme not in {"http", "https"} or url.hostname not in {
        "creativecommons.org",
        "www.creativecommons.org",
    }:
        return None
    path = url.path.rstrip("/")
    if path not in {"/licenses/by/2.0", "/licenses/by/4.0", "/publicdomain/zero/1.0"}:
        return None
    return f"https://creativecommons.org{path}/"


def download(url: str, path: Path) -> Path:
    path = external(path)
    if path.is_file() and path.stat().st_size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        for attempt in range(3):
            try:
                with urlopen(url, timeout=90) as response, staged.open("wb") as output:
                    shutil.copyfileobj(response, output)
                expected = response.headers.get("Content-Length")
                received = staged.stat().st_size
                if not received or (expected is not None and received != int(expected)):
                    raise URLError(f"Incomplete download from {url}")
                staged.replace(path)
                return path
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
                sleep(2**attempt)
    raise RuntimeError(f"Download failed: {url}")


def rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def merge_pseudo(human: Sequence[Box], predictions: Iterable[tuple[Box, float]]) -> tuple[Box, ...]:
    return tuple(
        box
        for box, score in predictions
        if box.cls != PHONE
        and score >= PSEUDO_CONFIDENCE
        and box.area > 0
        and all(box.iou(existing) < PSEUDO_HUMAN_IOU for existing in human)
    )


def handheld(boxes: Sequence[Box]) -> bool:
    people = [box for box in boxes if box.cls == PERSON]
    return any(box.intersection(person) > 0 for box in boxes if box.cls == PHONE for person in people)


def oi_boxes(row: dict[str, str], cls: int) -> Box:
    return Box(cls, *(float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax")))


def oi_samples(
    cache: Path,
    split: str,
    seed: int,
    *,
    manual_ids: set[str] | None = None,
) -> Iterator[Sample]:
    descriptions = download(f"{OI}/v7/oidv7-class-descriptions-boxable.csv", cache / "oi-classes.csv")
    with descriptions.open(encoding="utf-8", newline="") as stream:
        mapping = {mid: OI_TO_COCO[name] for mid, name in csv.reader(stream) if name in OI_TO_COCO}
    if set(mapping.values()) != set(OI_TO_COCO.values()):
        raise ValueError("Open Images class descriptions are missing a requested COCO mapping")
    annotations = download(OI_BOXES[split], cache / f"oi-{split}-boxes.csv")
    phone_ids = {
        row["ImageID"]
        for row in rows(annotations)
        if mapping.get(row["LabelName"]) == PHONE and row["IsGroupOf"] == row["IsDepiction"] == "0"
    }
    boxes: dict[str, list[Box]] = defaultdict(list)
    mixed_source: set[str] = set()
    person_groups: set[str] = set()
    for row in rows(annotations):
        image_id = row["ImageID"]
        cls = mapping.get(row["LabelName"])
        if split == "train" and image_id in phone_ids and cls == PERSON and row["IsGroupOf"] == "1":
            person_groups.add(image_id)
        if manual_ids and image_id in manual_ids and cls in {PHONE, PERSON} and row["Source"] != "xclick":
            mixed_source.add(image_id)
        if image_id in phone_ids and cls is not None and row["IsGroupOf"] == row["IsDepiction"] == "0":
            box = oi_boxes(row, cls)
            if box.x2 > box.x1 and box.y2 > box.y1:
                boxes[image_id].append(box)
    subset = OI_SPLITS[split]
    metadata_name = (
        "train-images-boxable-with-rotation.csv" if split == "train" else f"{subset}-images-with-rotation.csv"
    )
    metadata = download(f"{OI}/2018_04/{subset}/{metadata_name}", cache / f"oi-{split}-images.csv")
    candidates = []
    for row in rows(metadata):
        image_id = row["ImageID"]
        labeled = boxes.get(image_id, [])
        license_name = license_url(row["License"])
        if image_id in person_groups and (manual_ids is None or image_id not in manual_ids):
            continue  # These images would supply background supervision for unboxed people during fitting.
        if image_id in mixed_source or not license_name or not handheld(labeled):
            continue
        # Person and demographic subclasses can both annotate the same instance.
        unique: list[Box] = []
        for box in sorted(labeled, key=lambda b: -b.area):
            if all(box.cls != other.cls or box.iou(other) < DUPLICATE_BOX_IOU for other in unique):
                unique.append(box)
        candidates.append(
            Sample(
                "oi",
                split,
                image_id,
                f"https://open-images-dataset.s3.amazonaws.com/{subset}/{image_id}.jpg",
                row["OriginalLandingURL"] or row["OriginalURL"],
                license_name,
                row["AuthorProfileURL"] if not row["Author"] else row["Author"],
                row["Title"],
                tuple(unique),
                subset,
            )
        )
    candidates.sort(key=lambda sample: sample.image_id)
    random.Random(seed).shuffle(candidates)
    yield from candidates


def normalized_coco_box(cls: int, bbox: list[float], width: int, height: int) -> Box | None:
    x, y, w, h = bbox
    box = Box(cls, max(0, x / width), max(0, y / height), min(1, (x + w) / width), min(1, (y + h) / height))
    return box if box.x2 > box.x1 and box.y2 > box.y1 else None


def balanced(samples: list[Sample], seed: int) -> Iterator[Sample]:
    """Round-robin target classes so scarce electronics and book labels survive smaller replay mixes."""
    random.Random(seed).shuffle(samples)
    pools = {
        COCO_IDS[name]: deque(s for s in samples if any(b.cls == COCO_IDS[name] for b in s.boxes))
        for name in TARGET_CLASSES
    }
    used: set[str] = set()
    while pools:
        for cls, pool in list(pools.items()):
            while pool and pool[0].image_id in used:
                pool.popleft()
            if not pool:
                del pools[cls]
                continue
            sample = pool.popleft()
            used.add(sample.image_id)
            yield sample


def flickr_id(url: str) -> str | None:
    parts = urlparse(url)
    if parts.hostname == "www.flickr.com" and parts.path == "/photo.gne":
        direct = re.search(r"(?:^|&)id=(\d+)(?:&|$)", parts.query)
        return direct[1] if direct else None
    if parts.hostname and ("." + parts.hostname).endswith((".flickr.com", ".staticflickr.com")):
        match = re.match(r"/photos/[^/]+/(\d+)(?:/|$)", parts.path) or re.match(
            r"(\d+)_", parts.path.rsplit("/", 1)[-1]
        )
        return match[1] if match else None
    return None


def coco_samples(cache: Path, source_split: str, split: str, seed: int) -> Iterator[Sample]:
    archive = download(f"{COCO}/annotations/annotations_trainval2017.zip", cache / "coco-annotations.zip")
    with ZipFile(archive) as zipped, zipped.open(f"annotations/instances_{source_split}.json") as stream:
        data = json.load(stream)
    names = {row["id"]: COCO_IDS[row["name"]] for row in data["categories"]}
    licenses = {row["id"]: license_url(row["url"]) for row in data["licenses"]}
    images = {row["id"]: row for row in data["images"] if licenses[row["license"]]}
    boxes: dict[int, list[Box]] = defaultdict(list)
    for row in data["annotations"]:
        image = images.get(row["image_id"])
        if image and not row["iscrowd"]:
            box = normalized_coco_box(names[row["category_id"]], row["bbox"], image["width"], image["height"])
            if box:
                boxes[image["id"]].append(box)
    targets = {COCO_IDS[name] for name in TARGET_CLASSES}
    samples = []
    for image_id, labeled in sorted(boxes.items()):
        if not any(box.cls in targets for box in labeled):
            continue
        image = images[image_id]
        original = image["flickr_url"]
        photo = flickr_id(original)
        samples.append(
            Sample(
                "coco",
                split,
                str(image_id),
                f"{COCO}/{source_split}/{image['file_name']}",
                f"https://www.flickr.com/photo.gne?id={photo}" if photo else original,
                str(licenses[image["license"]]),
                "",
                "",
                tuple(labeled),
                source_split,
            )
        )
    del data, images, boxes
    yield from balanced(samples, seed)


def photo_identity(sample: Sample) -> str:
    return flickr_id(sample.original) or sample.original or f"{sample.source}:{sample.image_id}"


def unique_photos(candidates: Iterable[Sample], seen: set[str]) -> Iterator[Sample]:
    for sample in candidates:
        identity = photo_identity(sample)
        if identity not in seen:
            seen.add(identity)
            yield sample


def select_images(
    candidates: Iterable[Sample],
    limit: int,
    directory: Path,
    seen: set[str],
    hashes: set[str],
) -> list[Sample]:
    selected: list[Sample] = []
    remaining = unique_photos(candidates, seen)
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
        while len(selected) < limit:
            batch = list(islice(remaining, min(DOWNLOAD_THREADS, limit - len(selected))))
            if not batch:
                break
            for entry, image in zip(
                batch,
                pool.map(
                    lambda row: download(row.url, directory / row.path),
                    batch,
                ),
                strict=True,
            ):
                checksum = digest(image)
                if checksum not in hashes:
                    hashes.add(checksum)
                    selected.append(entry)
    if not selected:
        raise ValueError("No licensed images match the requested dataset split")
    return selected


def select_coco_training(
    candidates: Iterator[Sample],
    oi_count: int,
    replay: int | None,
    directory: Path,
    seen: set[str],
    hashes: set[str],
    retention_count: int = COCO_RETENTION_IMAGES,
) -> tuple[list[Sample], list[Sample]]:
    retention = select_images(
        (replace(sample, split=COCO_RETENTION_SPLIT) for sample in candidates),
        retention_count,
        directory,
        seen,
        hashes,
    )
    replay_count = oi_count * COCO_REPLAY_RATIO if replay is None else replay
    training = select_images(candidates, replay_count, directory, seen, hashes)
    if len(retention) != retention_count or len(training) != replay_count:
        raise ValueError(
            f"COCO train2017 supplied {len(retention)}/{retention_count} retention images "
            f"and {len(training)}/{replay_count} replay images"
        )
    return retention, training


def pseudo_labels(
    weights: Path,
    directory: Path,
    samples: Sequence[Sample],
    device: str,
    cache: Path,
) -> dict[str, tuple[Box, ...]]:
    from ultralytics.models.yolo.model import YOLO

    fingerprint = digest(weights)
    cache = cache / f"{fingerprint}-{IMAGE_SIZE}-{PSEUDO_CONFIDENCE}"
    keys = {s.image_id: cache / f"{s.image_id}-{digest(directory / s.path)}.json" for s in samples}
    model = YOLO(str(weights), task="detect")
    if model.names != dict(enumerate(COCO_NAMES)):
        raise ValueError("Pseudo-label weights must use the COCO-80 vocabulary")
    missing = [s for s in samples if not keys[s.image_id].is_file()]
    for offset in range(0, len(missing), PSEUDO_BATCH):
        batch = missing[offset : offset + PSEUDO_BATCH]
        predictions = model.predict(
            [str(directory / s.path) for s in batch],
            imgsz=IMAGE_SIZE,
            device=device,
            conf=PSEUDO_CONFIDENCE,
            verbose=False,
        )
        for sample, result in zip(batch, predictions, strict=True):
            boxes = result.boxes
            items = (
                []
                if boxes is None
                else [
                    [int(cls), *xy, score]
                    for cls, xy, score in zip(
                        boxes.cls.tolist(), boxes.xyxyn.tolist(), boxes.conf.tolist(), strict=True
                    )
                ]
            )
            key = keys[sample.image_id]
            key.parent.mkdir(parents=True, exist_ok=True)
            staged = key.with_suffix(".tmp")
            staged.write_text(json.dumps(items), encoding="utf-8")
            staged.replace(key)
    return {
        s.image_id: merge_pseudo(
            s.boxes,
            (
                (Box(cls, x1, y1, x2, y2), score)
                for cls, x1, y1, x2, y2, score in json.loads(keys[s.image_id].read_text(encoding="utf-8"))
            ),
        )
        for s in samples
    }


def write_manifest(path: Path, entries: Sequence[Attribution]) -> None:
    path = external(path)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for entry in entries:
            stream.write(json.dumps(asdict(entry), ensure_ascii=False, sort_keys=True) + "\n")


def write_sample(directory: Path, sample: Sample, pseudo: Sequence[Box]) -> Attribution:
    label = label_path(directory / sample.path)
    label.parent.mkdir(parents=True, exist_ok=True)
    label.write_text("".join(f"{box.yolo()}\n" for box in (*sample.boxes, *pseudo)), encoding="utf-8")
    return Attribution(
        sample.source,
        sample.split,
        sample.source_split or sample.split,
        sample.image_id,
        flickr_id(sample.original),
        sample.path.as_posix(),
        sample.url,
        sample.original,
        sample.author,
        sample.title,
        sample.image_license,
        CC_BY_4,
        dict(Counter(COCO_NAMES[b.cls] for b in sample.boxes)),
        dict(Counter(COCO_NAMES[b.cls] for b in pseudo)),
    )


def prepare(
    root: Path,
    weights: Path,
    device: str,
    seed: int,
    oi_train: int,
    oi_val: int,
    oi_test: int,
    replay: int | None,
    coco_test: int,
) -> Path:
    directory = external(root / "handheld_phone")
    cache = external(root / "detector_downloads")
    weights = external(weights)
    if not weights.is_file():
        raise FileNotFoundError(f"Missing base weights: {weights}")
    counts = (oi_train, oi_val, oi_test, coco_test)
    if min(counts) < 1 or (replay is not None and replay < 1) or max(oi_val, oi_test) > MAX_HELD_OUT:
        raise ValueError(f"Split sizes must be positive, and OI val/test are capped at {MAX_HELD_OUT} each")
    seen: set[str] = set()
    hashes: set[str] = set()
    splits: dict[str, list[Path]] = defaultdict(list)
    selected: list[Sample] = []
    reserved = read_oi_holdouts()
    reserved_ids = {image_id for ids in reserved.values() for image_id in ids}
    # Reserve held-out photos before selecting training photos, including cross-source Flickr matches.
    for split, cap in (("val", oi_val), ("test", oi_test)):
        official_count = OFFICIAL_OI_IMAGES[split]
        if official_count + len(reserved[split]) > cap:
            raise ValueError(f"Open Images {split} cap would truncate the frozen hold-out")
        official = list(oi_samples(cache, split, seed))
        if len(official) != official_count or reserved_ids.intersection(s.image_id for s in official):
            raise ValueError(f"Open Images {split} index differs from the official Version 1 split")
        accepted = select_images(official, official_count, directory, seen, hashes)
        if len(accepted) != official_count:
            raise ValueError(f"Duplicate image in the official Open Images {split} split")
        selected.extend(accepted)
    oi_candidates = list(oi_samples(cache, "train", seed, manual_ids=reserved_ids))
    oi_by_id = {sample.image_id: sample for sample in oi_candidates if sample.image_id in reserved_ids}
    missing_ids = reserved_ids - oi_by_id.keys()
    if missing_ids:
        raise ValueError(f"Frozen Open Images IDs fail the manual-box/license filter: {sorted(missing_ids)}")
    for split, ids in reserved.items():
        chosen = select_images(
            (replace(oi_by_id[image_id], split=split) for image_id in ids),
            len(ids),
            directory,
            seen,
            hashes,
        )
        if len(chosen) != len(ids):
            raise ValueError(f"Duplicate Flickr ID or file hash in the frozen Open Images {split} split")
        selected.extend(chosen)
        print(f"oi {split}: {OFFICIAL_OI_IMAGES[split]} official + {len(chosen)} reserved", flush=True)
    selected.extend(
        select_images(coco_samples(cache, "val2017", "coco_test", seed), coco_test, directory, seen, hashes)
    )
    oi_training = select_images(
        (s for s in oi_candidates if s.image_id not in reserved_ids),
        oi_train,
        directory,
        seen,
        hashes,
    )
    selected.extend(oi_training)
    retention, replay_samples = select_coco_training(
        coco_samples(cache, "train2017", "train", seed),
        len(oi_training),
        replay,
        directory,
        seen,
        hashes,
    )
    selected.extend(retention)
    selected.extend(replay_samples)
    identities = {}
    for sample in selected:
        image = directory / sample.path
        splits[sample.split].append(image)
        identities[image] = (sample.image_id, flickr_id(sample.original))
    check_disjoint(splits, identities)
    for key, values in splits.items():
        print(f"{key}: {len(values)} images", flush=True)
    pseudo = pseudo_labels(weights, directory, oi_training, device, cache / "pseudo")
    entries = [
        write_sample(
            directory,
            sample,
            pseudo.get(sample.image_id, ()) if sample.source == "oi" and sample.split == "train" else (),
        )
        for sample in selected
    ]
    write_manifest(directory / "attribution.jsonl", entries)
    return write_dataset(directory, splits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data/external")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--oi-train", type=int, default=3000)
    parser.add_argument("--oi-val", type=int, default=350)
    parser.add_argument("--oi-test", type=int, default=350)
    parser.add_argument(
        "--replay", type=int, help=f"override the default {COCO_REPLAY_RATIO}:1 COCO-to-OI ratio"
    )
    parser.add_argument("--coco-test", type=int, default=500)
    args = parser.parse_args()
    if sys.platform == "win32":
        parser.error("Prepare the full detector dataset on Kaggle. Windows uses the returned run bundle.")
    try:
        print(
            prepare(
                args.root,
                args.weights,
                args.device,
                args.seed,
                args.oi_train,
                args.oi_val,
                args.oi_test,
                args.replay,
                args.coco_test,
            )
        )
    except (ValueError, FileNotFoundError, HTTPError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
