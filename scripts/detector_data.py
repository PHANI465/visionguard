"""COCO vocabulary, YOLO layouts and input validation shared by the detector tools."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE_WEIGHTS = "yolov8s.pt"
IMAGE_SIZE = 480
SEED = 42
MAX_HELD_OUT = 500
COCO_REPLAY_RATIO = 4
COCO_RETENTION_SPLIT = "coco_val"
COCO_RETENTION_IMAGES = 300
OFFICIAL_OI_IMAGES = {"val": 23, "test": 68}
OI_HOLDOUT_IDS = ROOT / "scripts/oi_phone_holdouts.txt"
COCO_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]
COCO_IDS = {name: i for i, name in enumerate(COCO_NAMES)}
TARGET_CLASSES = ("cell phone", "person", "book", "laptop", "tv")
PHONE = COCO_IDS["cell phone"]
PERSON = COCO_IDS["person"]
OI_TO_COCO = {
    "Mobile phone": PHONE,
    **dict.fromkeys(("Person", "Man", "Woman", "Boy", "Girl"), PERSON),
    "Book": COCO_IDS["book"],
    "Laptop": COCO_IDS["laptop"],
    **dict.fromkeys(("Television", "Computer monitor"), COCO_IDS["tv"]),
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def external(path: Path) -> Path:
    resolved = path.resolve()
    excluded = {"sample_videos", "oep", "oep database"}
    if any(part.casefold() in excluded for part in (*path.parts, *resolved.parts)):
        raise ValueError(f"Evaluation-only input: {path}")
    return resolved


def digest(path: Path) -> str:
    with external(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class Box:
    cls: int
    x1: float
    y1: float
    x2: float
    y2: float

    def intersection(self, other: "Box") -> float:
        return max(0.0, min(self.x2, other.x2) - max(self.x1, other.x1)) * max(
            0.0, min(self.y2, other.y2) - max(self.y1, other.y1)
        )

    def iou(self, other: "Box") -> float:
        shared = self.intersection(other)
        return shared / (self.area + other.area - shared) if shared else 0.0

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def yolo(self) -> str:
        return (
            f"{self.cls} {(self.x1 + self.x2) / 2:.8f} {(self.y1 + self.y2) / 2:.8f} "
            f"{self.x2 - self.x1:.8f} {self.y2 - self.y1:.8f}"
        )


def label_path(image: Path) -> Path:
    parts = list(image.parts)
    try:
        index = len(parts) - 1 - parts[::-1].index("images")
    except ValueError as exc:
        raise ValueError(f"YOLO images must be under an images directory: {image}") from exc
    parts[index] = "labels"
    return external(Path(*parts).with_suffix(".txt"))


def read_boxes(image: Path) -> list[Box]:
    boxes = []
    for line in label_path(image).read_text(encoding="utf-8").splitlines():
        cls, x, y, w, h = map(float, line.split())
        if cls not in range(len(COCO_NAMES)) or not (w > 0 and h > 0):
            raise ValueError(f"Invalid COCO-80 label in {image}: {line}")
        boxes.append(Box(int(cls), x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return boxes


def image_files(root: Path, entries: str | list[str]) -> list[Path]:
    images: set[Path] = set()
    for item in [entries] if isinstance(entries, str) else entries:
        path = external(root / item)
        if path.is_dir():
            images.update(external(p) for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        elif path.suffix.lower() == ".txt":
            images.update(
                external(path.parent / line.strip())
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        else:
            images.add(path)
    if not images or any(not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES for p in images):
        raise ValueError("Dataset split must contain existing images")
    for image in images:
        if not label_path(image).is_file():
            raise ValueError(f"Missing label file for {image}")
    return sorted(images)


def read_oi_holdouts(path: Path = OI_HOLDOUT_IDS) -> dict[str, list[str]]:
    holdouts: dict[str, list[str]] = {split: [] for split in OFFICIAL_OI_IMAGES}
    seen: set[str] = set()
    for line in external(path).read_text(encoding="ascii").splitlines():
        if not line or line.startswith("#"):
            continue
        split, image_id = line.split()
        if (
            split not in holdouts
            or len(image_id) != 16
            or any(c not in "0123456789abcdef" for c in image_id)
            or image_id in seen
        ):
            raise ValueError(f"Invalid or duplicate frozen Open Images ID: {line}")
        holdouts[split].append(image_id)
        seen.add(image_id)
    for split, ids in holdouts.items():
        if not ids or len(ids) + OFFICIAL_OI_IMAGES[split] > MAX_HELD_OUT:
            raise ValueError(f"Invalid frozen Open Images {split} size: {len(ids)}")
    return holdouts


def check_disjoint(
    splits: Mapping[str, Sequence[Path]],
    identities: Mapping[Path, tuple[str, str | None]] | None = None,
) -> None:
    seen: dict[tuple[str, str], str] = {}
    for split, images in splits.items():
        for image in images:
            keys = [("file hash", digest(image))]
            if identities is not None:
                image_id, flickr_id = identities[image]
                keys.append(("image ID", image_id))
                if flickr_id:
                    keys.append(("Flickr ID", flickr_id))
            for kind, key in keys:
                earlier = seen.setdefault((kind, key), split)
                if earlier != split:
                    raise ValueError(f"Split leakage between {earlier} and {split} by {kind}: {image}")


def write_dataset(root: Path, splits: Mapping[str, Sequence[Path]], filename: str = "data.yaml") -> Path:
    """Write relative lists for portable prepared data and absolute entries for Ultralytics when needed."""
    root = external(root)
    root.mkdir(parents=True, exist_ok=True)
    descriptor: dict[str, str | list[str]] = {"names": COCO_NAMES}
    yaml_path = root / filename
    for split, images in splits.items():
        listing = root / f"{yaml_path.stem}-{split}.txt"
        listing.write_text(
            "".join(
                f"./{path.relative_to(root).as_posix()}\n"
                if path.is_relative_to(root)
                else f"{path.as_posix()}\n"
                for path in images
            ),
            encoding="utf-8",
        )
        descriptor[split] = listing.name
    yaml_path.write_text(yaml.safe_dump(descriptor, sort_keys=False), encoding="utf-8")
    return yaml_path


def read_dataset(path: Path, keys: Sequence[str]) -> dict[str, list[Path]]:
    path = external(path)
    if not path.is_file():
        raise FileNotFoundError(f"No external detector dataset at {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = raw["names"]
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    if names != COCO_NAMES:
        raise ValueError("Detector data must use the full, ordered COCO-80 vocabulary")
    root = external(path.parent / (raw.get("path") or "."))
    return {key: image_files(root, raw[key]) for key in keys}
