"""Per-label counts and the summary metrics the eval spec defines (see ``specs/eval_v1.json``)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from backend.core.types import HandGesture
from backend.model_release.arms import Predictions
from backend.model_release.cohort import Cohort
from backend.model_release.spec import EvalSpec


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def label_metrics(
    truth: Sequence[HandGesture], predicted: Sequence[HandGesture], labels: Sequence[HandGesture]
) -> dict[str, dict[str, float | int | None]]:
    if len(truth) != len(predicted):
        raise ValueError("every case needs exactly one prediction")
    out: dict[str, dict[str, float | int | None]] = {}
    for g in labels:
        tp = sum(t == g and p == g for t, p in zip(truth, predicted, strict=True))
        support = sum(t == g for t in truth)
        count = sum(p == g for p in predicted)
        precision, recall = _ratio(tp, count), _ratio(tp, support)
        f1: float | None
        if support == 0:
            f1 = None
        elif not precision or not recall:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        out[g.value] = {
            "support": support,
            "predicted": count,
            "tp": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return out


def score(cohort: Cohort, predictions: Predictions, spec: EvalSpec) -> dict[str, object]:
    truth, predicted = cohort.labels, predictions.gestures
    per_label = label_metrics(truth, predicted, spec.labels)
    scored = [k for k, v in per_label.items() if v["support"]]
    f1s = [float(per_label[k]["f1"] or 0.0) for k in scored]
    critical = per_label[spec.critical.value]
    n = len(truth)
    return {
        "cases": n,
        "accuracy": _ratio(sum(t == p for t, p in zip(truth, predicted, strict=True)), n),
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "macro_f1_labels": scored,
        "critical": {
            "label": spec.critical.value,
            "precision": critical["precision"],
            "precision_denominator": critical["predicted"],
            "recall": critical["recall"],
            "recall_denominator": critical["support"],
        },
        "abstention_rate": _ratio(int(predictions.abstained.sum()), n),
        "fallback_rate": _ratio(int(predictions.fallback.sum()), n),
        "per_label": per_label,
        "too_small_labels": [k for k in scored if int(per_label[k]["support"] or 0) < spec.min_support],
    }


def fine_slices(cohort: Cohort, predictions: Predictions, spec: EvalSpec) -> dict[str, object]:
    """Informational: how often each source class ends up with its expected HandGesture."""
    support = Counter(cohort.fine)
    hits = Counter(
        f for f, t, p in zip(cohort.fine, cohort.labels, predictions.gestures, strict=True) if t == p
    )
    return {
        f: {"support": n, "label_recall": hits[f] / n, "too_small": n < spec.min_support}
        for f, n in sorted(support.items())
    }
