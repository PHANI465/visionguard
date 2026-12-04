"""Evaluate heuristic, learned and hybrid classifiers on held-out recordings."""

import argparse
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from backend.activity.heuristic import HeuristicActivityClassifier
from backend.activity.hybrid import HybridActivityClassifier
from backend.activity.model import TemporalModelClassifier
from backend.activity.recordings import (
    LABELS,
    grouped_split,
    recordings,
    synthetic_recordings,
    window_targets,
)
from backend.anomaly.profiles import load_builtin_profiles
from backend.anomaly.scorer import HybridAnomalyScorer
from backend.config import get_settings
from backend.core.protocols import ActivityClassifier
from backend.core.testing import make_fused
from backend.core.types import ActivityPrediction, FusedFeatures


def evaluate(
    directory: Path,
    model_path: Path,
    out: Path,
    profile_name: str = "exam_strict",
    *,
    synthetic: bool = False,
) -> None:
    settings = get_settings()
    profile = load_builtin_profiles(settings.rules_dir)[profile_name]
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    checkpoint = torch.load(model_path, weights_only=True, map_location="cpu")
    records = recordings(directory)
    if "split" in checkpoint:
        by_name = {r.path.name: r for r in records}
        test = [by_name[name] for name in checkpoint["split"]["test"]]
    else:
        _, _, test = grouped_split(records, checkpoint.get("seed", 7))
    names = ("Heuristic", "GRU", "Hybrid")
    guesses: dict[str, list[int]] = {k: [] for k in names}
    anomaly_scores: dict[str, list[float]] = {k: [] for k in names}
    actual: list[int] = []
    event_truth: list[int] = []
    model = TemporalModelClassifier(model_path)
    for recording in test:

        def heuristic() -> HeuristicActivityClassifier:
            return HeuristicActivityClassifier(model.window_size, model.stride)

        classifiers: dict[str, ActivityClassifier] = {
            "Heuristic": heuristic(),
            "GRU": model,
            "Hybrid": HybridActivityClassifier(heuristic(), model, settings.activity_confidence_threshold),
        }
        scorers = {k: HybridAnomalyScorer(profile, settings.target_fps) for k in names}
        predictions: dict[str, ActivityPrediction | None] = dict.fromkeys(names)
        targets = dict(window_targets(recording.labels, model.window_size, 1))
        frames: deque[FusedFeatures] = deque(maxlen=model.window_size)
        for i, signals in enumerate(recording.signals()):
            fused = make_fused(
                i, float(recording.timestamps[i]), signals=signals, vector=recording.vectors[i]
            )
            frames.append(fused)
            start = i + 1 - model.window_size
            classify = (i + 1) % model.stride == 0
            if classify and start in targets:
                actual.append(targets[start])
            if recording.events is not None:
                event_truth.append(int(recording.events[i]))
            for name in names:
                if classify:
                    prediction = classifiers[name].predict(list(frames))
                    predictions[name] = prediction
                    if start in targets:
                        guesses[name].append(LABELS.index(prediction.label))
                result = scorers[name].update(fused, predictions[name])
                if recording.events is not None:
                    anomaly_scores[name].append(result.score)
    if not actual:
        raise ValueError("Test split has no fully labeled classification windows")
    lines = [
        "# Synthetic activity evaluation" if synthetic else "# Activity evaluation",
        "",
        f"Held-out recordings ({len(test)}): " + ", ".join(r.path.name for r in test),
        "",
        f"Evaluated {len(actual)} windows. Anomaly profile: {profile_name}.",
    ]
    indices = list(range(len(LABELS)))
    for name in names:
        precision, recall, f1, support = precision_recall_fscore_support(
            actual, guesses[name], labels=indices, zero_division=0
        )
        lines.extend(
            [
                "",
                f"## {name}",
                "",
                f"Macro-F1: {f1.mean():.4f}",
                "",
                "| Activity | Precision | Recall | F1 | Support |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for i, label in enumerate(LABELS):
            lines.append(
                f"| {label.value} | {precision[i]:.3f} | {recall[i]:.3f} | {f1[i]:.3f} | {support[i]} |"
            )
        lines.extend(
            [
                "",
                "Confusion matrix, with observed labels in rows and predicted labels in columns.",
                "",
                "| Observed | " + " | ".join(LABELS) + " |",
                "|---" + "|---:" * len(LABELS) + "|",
            ]
        )
        for label, row in zip(LABELS, confusion_matrix(actual, guesses[name], labels=indices), strict=True):
            lines.append(f"| {label.value} | " + " | ".join(str(n) for n in row) + " |")
        auc = (
            f"{roc_auc_score(event_truth, anomaly_scores[name]):.4f}"
            if len(set(event_truth)) == 2
            else "unavailable (requires labeled positive and negative frames)"
        )
        lines.extend(["", f"Frame-level anomaly ROC AUC: {auc}"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/training/activities"))
    parser.add_argument("--model", type=Path, default=Path("models/activity_gru.pt"))
    parser.add_argument(
        "--out", type=Path, default=Path(f"docs/plan/reports/activity-eval-{datetime.now(UTC):%Y-%m-%d}.md")
    )
    parser.add_argument("--profile", default="exam_strict")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if args.synthetic:
        seed = torch.load(args.model, weights_only=True, map_location="cpu").get("seed", 7)
        with TemporaryDirectory(dir=get_settings().data_dir) as tmp:
            synthetic_recordings(Path(tmp), seed)
            evaluate(Path(tmp), args.model, args.out, args.profile, synthetic=True)
    else:
        evaluate(args.data, args.model, args.out, args.profile)
    print(args.out)


if __name__ == "__main__":
    main()
