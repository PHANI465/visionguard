"""Evaluate heuristic, learned and hybrid classifiers on held-out recordings."""

import argparse
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

from backend.activity.clips import clip_labels, replay
from backend.activity.heuristic import HeuristicActivityClassifier
from backend.activity.hybrid import HybridActivityClassifier, build_classifier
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
from backend.tracking.cache import perception_fingerprint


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


def evaluate_clips(
    directory: Path, labels: Path, model_path: Path, profile_name: str, folds: Path | None = None
) -> str:
    """Compare candidates and the deployed decision against the same timestamp labels as the pipeline."""
    settings = get_settings()
    segments = clip_labels(labels)
    fingerprint = perception_fingerprint(settings)
    cached = {r.path.stem: r for r in recordings(directory, expected_fingerprint=fingerprint)}
    profile = load_builtin_profiles(settings.rules_dir)[profile_name]
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    default_folds = model_path.parent / f"{model_path.stem}.loco"
    if folds is None and default_folds.is_dir():
        folds = default_folds
    source = "held-out clip checkpoints" if folds else str(model_path)
    rows = [
        f"GRU and hybrid evaluation uses {source}. Deployed uses the session classifier factory.",
        "",
        "| Clip | Heuristic | GRU | Hybrid | Deployed | Focused max |",
        "|---|---:|---:|---:|---:|---|",
    ]
    totals: dict[str, int] = {}
    events = []
    count = 0
    for clip, truth in sorted(segments.items()):
        stem = Path(clip).stem
        if stem not in cached:
            raise ValueError(f"Missing cache for {clip} in {directory}")
        record = cached[stem]
        path = folds / f"{stem}.pt" if folds else model_path
        classifiers: dict[str, ActivityClassifier] = {
            "heuristic": HeuristicActivityClassifier(
                settings.activity_window_frames, settings.activity_stride_frames
            )
        }
        if path.exists():
            model = TemporalModelClassifier(path)
            if folds is not None and (
                model.split.get("test") != [record.path.name]
                or record.path.name in model.split.get("train", []) + model.split.get("validation", [])
            ):
                raise ValueError(f"{path} does not hold out {record.path.name}")
            classifiers["gru"] = model
            classifiers["hybrid"] = HybridActivityClassifier(
                HeuristicActivityClassifier(settings.activity_window_frames, settings.activity_stride_frames),
                model,
                settings.activity_confidence_threshold,
            )
        elif folds is not None:
            raise FileNotFoundError(path)
        classifiers["deployed"] = build_classifier(settings)
        cells = {}
        for name, classifier in classifiers.items():
            result = replay(
                record,
                truth,
                classifier,
                HybridAnomalyScorer(profile, settings.target_fps) if name == "deployed" else None,
            )
            cells[name] = f"{result.correct / max(1, result.total):.1%} ({result.correct}/{result.total})"
            totals[name] = totals.get(name, 0) + result.correct
            if name == "deployed":
                count += result.total
                cells["focused"] = result.focused_max.value
                for ts, event in result.events:
                    flags = ", ".join(event.flags) or "baseline"
                    events.append(f"| {clip} | {ts:.1f} | {event.level.value} | {flags} |")
        rows.append(
            "| "
            + " | ".join(
                [
                    clip,
                    *(
                        cells.get(k, "unavailable")
                        for k in ("heuristic", "gru", "hybrid", "deployed", "focused")
                    ),
                ]
            )
            + " |"
        )
    rows.append(
        "| Overall | "
        + " | ".join(
            f"{totals[k] / max(1, count):.1%} ({totals[k]}/{count})" if k in totals else "unavailable"
            for k in ("heuristic", "gru", "hybrid", "deployed")
        )
        + " | |"
    )
    if events:
        rows.extend(
            [
                "",
                "### Deployed anomaly events",
                "",
                "| Clip | Seconds | Level | Flags |",
                "|---|---:|---|---|",
                *events,
            ]
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--clips", action="store_true", help="Replay cached clips at the pipeline cadence")
    parser.add_argument("--labels", type=Path, default=Path("data/sample_videos/labels.csv"))
    parser.add_argument("--folds", type=Path, help="Evaluate each clip with its held-out checkpoint")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", default="exam_strict")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    args.model = args.model or get_settings().models_dir / (
        "activity_gru_loco.pt" if args.clips else "activity_gru.pt"
    )
    if args.clips:
        report = evaluate_clips(
            args.data or Path("data/training/clips"), args.labels, args.model, args.profile, args.folds
        )
        print(report)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(report + "\n", encoding="utf-8")
        return
    args.data = args.data or Path("data/training/activities")
    args.out = args.out or Path(f"docs/plan/reports/activity-eval-{datetime.now(UTC):%Y-%m-%d}.md")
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
