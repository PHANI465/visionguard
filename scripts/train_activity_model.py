"""Train a CPU activity GRU with recording-level holdouts."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from backend.activity.clips import clip_labels, replay, validate_duration
from backend.activity.heuristic import HeuristicActivityClassifier
from backend.activity.hybrid import HybridActivityClassifier
from backend.activity.model import ActivityGRU, TemporalModelClassifier
from backend.activity.recordings import (
    LABELS,
    Recording,
    grouped_split,
    recordings,
    synthetic_recordings,
    window_targets,
)
from backend.config import get_settings
from backend.core.features import FEATURE_INDEX, FEATURE_SCHEMA_VERSION, POSE_SLICE
from backend.core.types import FloatArray


@dataclass(frozen=True)
class TrainingOptions:
    warp_min: float = 0.35
    warp_max: float = 0.65
    mirror_probability: float = 0.5
    feature_dropout: float = 0.025
    noise_std: float = 0.005
    min_feature_std: float = 0.01
    patience: int = 7


OPTIONS = TrainingOptions()

# MediaPipe eye landmarks precede the alternating left/right limb pairs.
MIRROR_ORDER = [
    0,
    4,
    5,
    6,
    1,
    2,
    3,
    8,
    7,
    *(other for left in range(9, 33, 2) for other in (left + 1, left)),
]


def augment(frames: FloatArray, rng: np.random.Generator) -> FloatArray:
    # Piecewise linear resampling keeps endpoints fixed.
    end = len(frames) - 1
    middle = rng.uniform(OPTIONS.warp_min, OPTIONS.warp_max) * end
    time = np.interp(np.arange(len(frames)), [0, middle, end], [0, end / 2, end])
    left = time.astype(np.intp)
    blend = (time - left).astype(np.float32)[:, None]
    out = frames[left] * (1 - blend) + frames[np.minimum(left + 1, end)] * blend
    if rng.random() < OPTIONS.mirror_probability:
        pose = out[:, POSE_SLICE].reshape(len(out), 33, 3)
        pose[:] = pose[:, MIRROR_ORDER]
        pose[:, :, 0] *= -1
        out[:, [FEATURE_INDEX[k] for k in ("head_yaw", "head_roll", "iris_dx")]] *= -1
    out += np.asarray(rng.normal(0, OPTIONS.noise_std, out.shape), dtype=np.float32)
    out[:, rng.random(out.shape[1]) < OPTIONS.feature_dropout] = 0
    return np.asarray(out, dtype=np.float32)


class Windows(Dataset[tuple[Tensor, int]]):
    def __init__(
        self,
        records: Sequence[Recording],
        mean: FloatArray,
        std: FloatArray,
        window: int,
        seed: int | None = None,
    ) -> None:
        self.records, self.window = records, window
        self.mean, self.std = mean, std
        self.rng = np.random.default_rng(seed) if seed is not None else None
        self.indices = [
            (i, start, target)
            for i, record in enumerate(records)
            for start, target in window_targets(record.labels, window, 1)
        ]
        if not self.indices:
            raise ValueError("Split has no fully labeled activity windows")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        file, start, label = self.indices[index]
        frames = self.records[file].vectors[start : start + self.window]
        if self.rng is not None:
            frames = augment(frames, self.rng)
        return torch.from_numpy((frames - self.mean) / self.std), label


def train(directory: Path, out: Path, epochs: int, seed: int = 7) -> float:
    train_files, val_files, test_files = grouped_split(recordings(directory), seed)
    return fit(train_files, val_files, test_files, out, epochs, seed)


def fit(
    train_files: list[Recording],
    val_files: list[Recording],
    test_files: list[Recording],
    out: Path,
    epochs: int,
    seed: int,
) -> float:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    features = np.concatenate([r.vectors[r.labels >= 0] for r in train_files])
    mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = features.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < OPTIONS.min_feature_std] = 1.0  # avoid magnifying noise in constant slots
    window, stride = 30, 5
    training = Windows(train_files, mean, std, window, seed)
    validation = Windows(val_files, mean, std, window)
    batches = DataLoader(training, batch_size=64, shuffle=True)
    val_batches = DataLoader(validation, batch_size=128)
    model = ActivityGRU()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    counts = np.bincount([target for _, _, target in training.indices], minlength=len(LABELS))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(1 / counts.clip(min=1), dtype=torch.float32))
    best, best_epoch = -1.0, 0
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        for frames, labels in batches:
            optimizer.zero_grad()
            loss = loss_fn(model(frames), labels)
            loss.backward()
            optimizer.step()
        model.eval()
        predicted, actual = [], []
        with torch.inference_mode():
            for frames, labels in val_batches:
                predicted.extend(model(frames).argmax(dim=1).tolist())
                actual.extend(labels.tolist())
        score = float(
            f1_score(actual, predicted, labels=list(range(len(LABELS))), average="macro", zero_division=0)
        )
        if score > best:
            best, best_epoch = score, epoch
            checkpoint = dict(
                state_dict=model.state_dict(),
                schema_version=FEATURE_SCHEMA_VERSION,
                labels=[label.value for label in LABELS],
                window=window,
                stride=stride,
                mean=mean.tolist(),
                std=std.tolist(),
                created_at=datetime.now(UTC).isoformat(),
                metrics={"validation_macro_f1": best, "epoch": epoch},
                seed=seed,
                split={
                    k: [r.path.name for r in group]
                    for k, group in (("train", train_files), ("validation", val_files), ("test", test_files))
                },
            )
            temporary = out.with_suffix(f".{uuid4().hex}.tmp")
            try:
                torch.save(checkpoint, temporary)
                temporary.replace(out)
            finally:
                temporary.unlink(missing_ok=True)
        elif epoch - best_epoch >= OPTIONS.patience:
            break
    return best


def train_clips(directory: Path, labels_path: Path, out: Path, epochs: int, seed: int) -> None:
    """Hold out a complete human clip; fit normalization and weights from the other files."""
    settings = get_settings()
    truth = clip_labels(labels_path)
    clips = recordings(directory)
    expected = {Path(name).stem for name in truth}
    if {clip.path.stem for clip in clips} != expected or len(clips) < 2:
        raise ValueError("Cache exactly one recording for each labeled clip before LOCO training")
    for clip in clips:
        # New annotations can score an existing perception cache without decoding the video again.
        # CE uses the first annotated label during an overlap; replay credits all valid labels.
        segments = truth[clip.path.with_suffix(".mp4").name]
        validate_duration(clip, segments)
        offsets = clip.timestamps - clip.timestamps[0]
        clip.labels = np.array(
            [next((LABELS.index(label) for a, b, label in segments if a <= ts < b), -1) for ts in offsets],
            dtype=np.int64,
        )
    folds = out.parent / f"{out.stem}.loco"
    folds.mkdir(parents=True, exist_ok=True)
    totals = dict.fromkeys(("heuristic", "gru", "hybrid"), 0)
    count = 0
    with TemporaryDirectory(dir=directory.parent) as tmp:
        synthetic_recordings(Path(tmp), seed)
        simulated = recordings(Path(tmp))
        # The same independent synthetic file selects the epoch in every fold and in the final fit.
        training, validation = simulated[:-1], simulated[-1:]
        for held in clips:
            path = folds / held.path.with_suffix(".pt").name
            fit([r for r in clips if r.path != held.path] + training, validation, [held], path, epochs, seed)
            model = TemporalModelClassifier(path)

            def heuristic() -> HeuristicActivityClassifier:
                return HeuristicActivityClassifier(
                    settings.activity_window_frames, settings.activity_stride_frames
                )

            classifiers = (
                ("heuristic", heuristic()),
                ("gru", model),
                (
                    "hybrid",
                    HybridActivityClassifier(heuristic(), model, settings.activity_confidence_threshold),
                ),
            )
            for name, classifier in classifiers:
                score = replay(held, truth[held.path.with_suffix(".mp4").name], classifier)
                totals[name] += score.correct
                if name == "heuristic":
                    count += score.total
            print(f"Scored held-out {held.path.name}", flush=True)
        if not count:
            raise ValueError("No labeled predictions in the LOCO holdouts")
        # Stage the final fit and the promotion evidence together before publishing the checkpoint.
        candidate = Path(tmp) / "candidate.pt"
        fit(clips + training, validation, [], candidate, epochs, seed)
        checkpoint = torch.load(candidate, weights_only=True, map_location="cpu")
        checkpoint["metrics"]["loco"] = {
            "clips": len(clips),
            "predictions": count,
            "heuristic_version": HeuristicActivityClassifier.name,
            "threshold": settings.activity_confidence_threshold,
            "window": settings.activity_window_frames,
            "stride": settings.activity_stride_frames,
            **{k: v / count for k, v in totals.items()},
        }
        temporary = out.with_suffix(f".{uuid4().hex}.tmp")
        try:
            torch.save(checkpoint, temporary)
            temporary.replace(out)
        finally:
            temporary.unlink(missing_ok=True)
        print(checkpoint["metrics"]["loco"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument(
        "--clips", action="store_true", help="Train real + synthetic with leave-one-clip-out validation"
    )
    parser.add_argument("--labels", type=Path, default=Path("data/sample_videos/labels.csv"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    args.out = args.out or get_settings().models_dir / (
        "activity_gru_loco.pt" if args.clips else "activity_gru.pt"
    )
    if args.clips:
        train_clips(args.data or Path("data/training/clips"), args.labels, args.out, args.epochs, args.seed)
        return
    if args.synthetic:
        with TemporaryDirectory(dir=get_settings().data_dir) as tmp:
            synthetic_recordings(Path(tmp), args.seed)
            score = train(Path(tmp), args.out, args.epochs, args.seed)
    else:
        score = train(args.data or Path("data/training/activities"), args.out, args.epochs, args.seed)
    print(f"{args.out}  validation macro-F1 {score:.4f}")


if __name__ == "__main__":
    main()
