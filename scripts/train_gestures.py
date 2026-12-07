"""Train the hand gesture MLP on HaGRIDv2 landmarks (P3).

Download the annotations (about 720 MB, CC BY-SA 4.0; MediaPipe landmarks for each hand):

    curl -L -o data/external/hagrid/annotations.zip \
      https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip

Then:

    uv run python scripts/train_gestures.py

HaGRID's own train / val / test splits are disjoint by subject. Validation picks the epoch and
the softmax temperature; the test split is scored once. The rule classifier
(``backend.hands.gestures``) is scored on the same test hands for comparison. Writes
``models/hand_gestures.npz`` and ``models/hand_gestures.json`` (metrics).
"""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from backend.core.types import FloatArray, HandGesture
from backend.hands.gestures import classify, fingers
from backend.hands.learned import MERGED, GestureModel, gesture_for, hand_features, mirror

Array = npt.NDArray[Any]  # landmark and label arrays of any dtype

SPLITS = ("train", "val", "test")
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TrainOptions:
    hidden: tuple[int, int] = (256, 128)
    dropout: float = 0.1
    epochs: int = 30
    batch: int = 2048
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 4
    aspect_jitter: float = 0.15  # x scale U(1 - j, 1 + j): the source frame aspect varies
    noise: float = 0.015  # landmark noise, in palm lengths
    seed: int = 7


def load_annotations(archive: Path, cache: Path) -> dict[str, Array]:
    """Every hand with 21 landmarks: points (N, 21, 2), labels, split, subject."""
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    points: list[list[list[float]]] = []
    labels: list[str] = []
    splits: list[int] = []
    subjects: list[str] = []
    with zipfile.ZipFile(archive) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".json"):
                continue
            parts = Path(name).parts
            split = next((SPLITS.index(p) for p in parts if p in SPLITS), None)
            if split is None:
                continue
            with zf.open(name) as fh:
                records = json.load(fh)
            for record in records.values():
                hands = record.get("hand_landmarks") or []
                for label, hand in zip(record.get("labels", []), hands, strict=False):
                    if not hand or len(hand) != 21:
                        continue
                    points.append(hand)
                    labels.append(MERGED.get(label, label))
                    splits.append(split)
                    subjects.append(str(record.get("user_id", "")))
            print(f"{name}: {len(points)} hands so far", flush=True)
    classes = sorted(set(labels))
    index = {c: i for i, c in enumerate(classes)}
    subject_ids = {s: i for i, s in enumerate(sorted(set(subjects)))}
    data = {
        "points": np.asarray(points, dtype=np.float32),
        "labels": np.asarray([index[label] for label in labels], dtype=np.int16),
        "split": np.asarray(splits, dtype=np.int8),
        "subject": np.asarray([subject_ids[s] for s in subjects], dtype=np.int32),
        "classes": np.asarray(classes),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **data)
    return data


def estimate_aspect(points: Array, sample: int = 200_000, seed: int = 0) -> float:
    """Frame width / height that the normalized landmarks came from. HaGRID gives no image size.
    In the right proportions a bone is as long lying across the picture as standing up in it:
    pick the aspect where the median relative length of near-horizontal and near-vertical
    bones agree."""
    rng = np.random.default_rng(seed)
    p = points[rng.choice(len(points), min(sample, len(points)), replace=False)].astype(np.float64)
    bones = [
        (a, b)
        for chain in (
            (0, 1, 2, 3, 4),
            (0, 5, 6, 7, 8),
            (0, 9, 10, 11, 12),
            (0, 13, 14, 15, 16),
            (0, 17, 18, 19, 20),
        )
        for a, b in pairwise(chain)
    ]
    best, best_gap = 1.0, math.inf
    for aspect in np.arange(0.40, 2.51, 0.01):
        q = p.copy()
        q[..., 0] *= aspect
        vec = np.stack([q[:, b] - q[:, a] for a, b in bones], axis=1)  # (n, 20, 2)
        length = np.linalg.norm(vec, axis=-1)
        rel = length / np.maximum(length.mean(axis=1, keepdims=True), 1e-9)
        angle = np.abs(np.degrees(np.arctan2(vec[..., 1], vec[..., 0])))
        flat = (angle < 20) | (angle > 160)
        upright = (angle > 70) & (angle < 110)
        gap = abs(math.log(np.median(rel[flat]) / np.median(rel[upright])))
        if gap < best_gap:
            best, best_gap = float(aspect), gap
    return best


def features(points: Array, aspect: float, chunk: int = 200_000) -> FloatArray:
    out = []
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk].astype(np.float64)
        p[..., 0] *= aspect
        out.append(hand_features(p))
    return np.concatenate(out)


def augmented(points: Array, aspect: float, rng: np.random.Generator, o: TrainOptions) -> FloatArray:
    p = points.astype(np.float64)
    p[..., 0] *= aspect * rng.uniform(1 - o.aspect_jitter, 1 + o.aspect_jitter, (len(p), 1))
    palm = np.linalg.norm(p[:, 9] - p[:, 0], axis=-1)[:, None, None]
    p += rng.normal(0, o.noise, p.shape) * palm
    flip = rng.random(len(p)) < 0.5
    p[flip] = mirror(p[flip])
    return hand_features(p)


class Net(nn.Module):
    def __init__(self, n_in: int, n_out: int, o: TrainOptions) -> None:
        super().__init__()
        a, b = o.hidden
        self.layers = nn.Sequential(
            nn.Linear(n_in, a),
            nn.ReLU(),
            nn.Dropout(o.dropout),
            nn.Linear(a, b),
            nn.ReLU(),
            nn.Linear(b, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)  # type: ignore[no-any-return]  # nn.Sequential is untyped


def to_model(
    net: Net, mean: FloatArray, std: FloatArray, classes: list[str], temperature: float
) -> GestureModel:
    linears = [m for m in net.layers if isinstance(m, nn.Linear)]
    weights = [
        (m.weight.detach().numpy().T.astype(np.float32), m.bias.detach().numpy().astype(np.float32))
        for m in linears
    ]
    return GestureModel(weights, mean, std, classes, temperature)


def fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    log_t = torch.zeros(1, requires_grad=True)
    optim = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
    loss_fn = nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        optim.zero_grad()
        loss = loss_fn(logits / log_t.exp(), targets)
        loss.backward()
        return cast(torch.Tensor, loss)

    optim.step(closure)  # type: ignore[no-untyped-call]  # torch's LBFGS.step is unannotated
    return float(log_t.exp())


def train(data: dict[str, Array], aspect: float, o: TrainOptions) -> tuple[GestureModel, dict[str, float]]:
    torch.manual_seed(o.seed)
    rng = np.random.default_rng(o.seed)
    classes = [str(c) for c in data["classes"]]
    split, labels, points = data["split"], data["labels"].astype(np.int64), data["points"]
    train_idx, val_idx = np.flatnonzero(split == 0), np.flatnonzero(split == 1)
    clean_train = features(points[train_idx], aspect)
    mean = clean_train.mean(axis=0)
    std = np.maximum(clean_train.std(axis=0), 1e-3)
    del clean_train
    val_x = torch.from_numpy((features(points[val_idx], aspect) - mean) / std)
    val_mirror = torch.from_numpy((features(mirror(points[val_idx].astype(np.float64)), aspect) - mean) / std)
    val_y = torch.from_numpy(labels[val_idx])
    net = Net(len(mean), len(classes), o)
    optim = torch.optim.AdamW(net.parameters(), lr=o.lr, weight_decay=o.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, o.epochs)
    loss_fn = nn.CrossEntropyLoss()
    best_acc, best_state, stale = -1.0, None, 0
    history = []
    for epoch in range(o.epochs):
        net.train()
        x = torch.from_numpy((augmented(points[train_idx], aspect, rng, o) - mean) / std)
        y = torch.from_numpy(labels[train_idx])
        order = torch.randperm(len(x))
        total = 0.0
        for start in range(0, len(x), o.batch):
            batch = order[start : start + o.batch]
            optim.zero_grad()
            loss = loss_fn(net(x[batch]), y[batch])
            loss.backward()
            optim.step()
            total += float(loss) * len(batch)
        sched.step()
        net.eval()
        with torch.no_grad():
            logits = (net(val_x) + net(val_mirror)) / 2
        acc = float((logits.argmax(1) == val_y).float().mean())
        history.append({"epoch": epoch + 1, "loss": total / len(x), "val_acc": acc})
        print(f"epoch {epoch + 1}: loss {total / len(x):.4f} val acc {acc:.4f}", flush=True)
        if acc > best_acc:
            best_acc, stale = acc, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= o.patience:
                break
    assert best_state is not None
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        logits = (net(val_x) + net(val_mirror)) / 2
    temperature = fit_temperature(logits, val_y)
    return to_model(net, mean, std, classes, temperature), {
        "val_acc": best_acc,
        "temperature": temperature,
        "epochs": len(history),
    }


def rule_gestures(points: Array, aspect: float) -> list[HandGesture]:
    out = []
    for hand in points:
        world = np.zeros((21, 3), dtype=np.float32)
        world[:, 0] = hand[:, 0] * aspect
        world[:, 1] = hand[:, 1]
        out.append(classify(fingers(world)))
    return out


def scores(truth: list[HandGesture], predicted: list[HandGesture]) -> dict[str, dict[str, float]]:
    out = {}
    for g in HandGesture:
        tp = sum(t == g and p == g for t, p in zip(truth, predicted, strict=True))
        fp = sum(t != g and p == g for t, p in zip(truth, predicted, strict=True))
        fn = sum(t == g and p != g for t, p in zip(truth, predicted, strict=True))
        out[g.value] = {
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "support": float(tp + fn),
        }
    out["accuracy"] = {"value": sum(t == p for t, p in zip(truth, predicted, strict=True)) / len(truth)}
    return out


def evaluate(
    model: GestureModel, data: dict[str, Array], aspect: float, rule_sample: int
) -> dict[str, object]:
    classes = model.classes
    test = np.flatnonzero(data["split"] == 2)
    points = data["points"][test].astype(np.float64)
    truth_names = [classes[i] for i in data["labels"][test]]
    scaled = points.copy()
    scaled[..., 0] *= aspect
    probs = np.concatenate(
        [model.probabilities(scaled[i : i + 100_000]) for i in range(0, len(scaled), 100_000)]
    )
    best = probs.argmax(1)
    class_acc = float(np.mean([classes[b] == t for b, t in zip(best, truth_names, strict=True)]))
    per_class = {
        c: float(np.mean([classes[b] == c for b, t in zip(best, truth_names, strict=True) if t == c]))
        for c in classes
    }
    confident = []
    for row in probs:
        b = int(row.argmax())
        g = gesture_for(classes[b])
        need = (
            model.thresholds.middle_finger_confidence
            if g == HandGesture.MIDDLE_FINGER
            else model.thresholds.min_confidence
        )
        confident.append(g if row[b] >= need else HandGesture.OTHER)
    truth = [gesture_for(t) for t in truth_names]
    rng = np.random.default_rng(0)
    pick = rng.choice(len(test), min(rule_sample, len(test)), replace=False)
    rule = rule_gestures(points[pick], aspect)
    confusions = Counter(
        (truth_names[i], classes[best[i]]) for i in range(len(test)) if classes[best[i]] != truth_names[i]
    )
    return {
        "test_hands": len(test),
        "class_accuracy": class_acc,
        "per_class_recall": per_class,
        "learned": scores(truth, confident),
        "rules_on_2d_sample": scores([truth[i] for i in pick], rule),
        "rule_sample": len(pick),
        "top_confusions": [[a, b, n] for (a, b), n in confusions.most_common(15)],
    }


def save(model: GestureModel, path: Path) -> None:
    arrays: dict[str, Array] = {
        "layers": np.asarray(len(model.weights)),
        "mean": model.mean.astype(np.float32),
        "std": model.std.astype(np.float32),
        "classes": np.asarray(model.classes),
        "temperature": np.asarray(model.temperature),
    }
    for i, (w, b) in enumerate(model.weights):
        arrays[f"w{i}"], arrays[f"b{i}"] = w, b
    np.savez(path, **arrays)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/external/hagrid/annotations.zip")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/training/hagrid/landmarks.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "models/hand_gestures.npz")
    parser.add_argument("--epochs", type=int, default=TrainOptions.epochs)
    parser.add_argument("--rule-sample", type=int, default=20_000)
    args = parser.parse_args()
    data = load_annotations(args.annotations, args.cache)
    counts = {str(c): int(n) for c, n in zip(data["classes"], np.bincount(data["labels"]), strict=True)}
    print(f"{len(data['labels'])} hands, {len(counts)} classes, splits {np.bincount(data['split']).tolist()}")
    aspect = estimate_aspect(data["points"][data["split"] == 0])
    print(f"estimated source aspect (w/h): {aspect:.2f}")
    options = TrainOptions(epochs=args.epochs)
    model, fit = train(data, aspect, options)
    report = {
        "aspect": aspect,
        "class_counts": counts,
        "fit": fit,
        "test": evaluate(model, data, aspect, args.rule_sample),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(model, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    test = report["test"]
    assert isinstance(test, dict)
    print(json.dumps({k: test[k] for k in ("class_accuracy", "learned", "rules_on_2d_sample")}, indent=1))


if __name__ == "__main__":
    main()
