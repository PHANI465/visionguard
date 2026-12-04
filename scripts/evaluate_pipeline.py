"""End-to-end evaluation on the labeled sample clips (lead-owned acceptance tool).

Runs the real pipeline (capture -> perception -> activity -> anomaly) on every
clip in labels.csv and scores it against the ground truth:

* activity accuracy per clip (a prediction is correct if it matches ANY label
  covering that time; unlabeled gaps are not scored)
* signal recall on the segments where a signal must fire, and false-positive
  rate on focused_work segments
* anomaly events: highest level reached during focused_work (should be none/low)
  and detection delay for the target segments

    uv run python scripts/evaluate_pipeline.py --profile exam_strict --out docs/plan/reports/eval.md
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.anomaly.profiles import load_builtin_profiles
from backend.config import Settings, get_settings
from backend.core.events import ActivityEvent, AnomalyEvent, VGEvent
from backend.core.protocols import Perceptor
from backend.core.types import Frame, FusedFeatures, SeverityLevel, Signals, SourceType
from backend.pipeline.manager import PipelineManager, build_perceptor

LEVEL_RANK = {SeverityLevel.NONE: 0, SeverityLevel.LOW: 1, SeverityLevel.MEDIUM: 2, SeverityLevel.HIGH: 3}

# label -> (signal predicate that must fire during that label)
SIGNAL_CHECKS: dict[str, tuple[str, Callable[[Signals], bool]]] = {
    "phone_use": ("phone_visible", lambda s: s.phone_visible),
    "multiple_people": ("person_count>=2", lambda s: s.person_count >= 2),
    "looking_away": ("gaze_off_screen", lambda s: s.gaze_off_screen),
    "reading": ("book_visible", lambda s: s.book_visible),
    "absent": ("no_person", lambda s: not s.pose_present and s.person_count == 0),
}
# signals that must NOT fire during focused_work
FALSE_POSITIVE_CHECKS: dict[str, Callable[[Signals], bool]] = {
    "phone_visible": lambda s: s.phone_visible,
    "person_count>=2": lambda s: s.person_count >= 2,
    "gaze_off_screen": lambda s: s.gaze_off_screen,
    "no_pose": lambda s: not s.pose_present,
}


@dataclass
class ClipResult:
    clip: str
    activity_ok: int = 0
    activity_n: int = 0
    runs: list[str] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    signal_hits: dict[str, list[int]] = field(default_factory=lambda: collections.defaultdict(lambda: [0, 0]))
    false_pos: dict[str, list[int]] = field(default_factory=lambda: collections.defaultdict(lambda: [0, 0]))
    focused_max_level: str = "none"
    error: str | None = None


class _Sink:
    def __init__(self) -> None:
        self.events: list[VGEvent] = []
        self._lock = threading.Lock()

    def emit(self, event: VGEvent) -> None:
        if isinstance(event, ActivityEvent | AnomalyEvent):
            with self._lock:
                self.events.append(event)


class _RecordingPerceptor:
    """Wraps the real perceptor and keeps (timestamp, signals) per frame."""

    def __init__(self, inner: Perceptor, out: list[tuple[float, Signals]]) -> None:
        self.inner, self.out = inner, out

    def process(self, frame: Frame) -> FusedFeatures:
        fused = self.inner.process(frame)
        self.out.append((fused.timestamp, fused.signals))
        return fused

    def close(self) -> None:
        self.inner.close()


def load_labels(path: Path) -> dict[str, list[tuple[float, float, str]]]:
    labels: dict[str, list[tuple[float, float, str]]] = collections.defaultdict(list)
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            labels[row["file"]].append((float(row["start_s"]), float(row["end_s"]), row["label"]))
    return labels


def truth_at(segments: list[tuple[float, float, str]], t: float) -> list[str]:
    return [label for start, end, label in segments if start <= t < end]


def evaluate_clip(
    path: Path, segments: list[tuple[float, float, str]], settings: Settings, profile: Any
) -> ClipResult:
    result = ClipResult(path.name)
    sink = _Sink()
    signals: list[tuple[float, Signals]] = []
    manager = PipelineManager(
        settings, sink, perceptor_factory=lambda s: _RecordingPerceptor(build_perceptor(s), signals)
    )
    runner = manager.start(uuid.uuid4(), SourceType.FILE, str(path), settings.target_fps, profile)
    t0 = float(getattr(runner.source, "_opened_ts", 0.0))
    runner.join()
    manager.shutdown()
    result.error = runner.error

    previous = None
    for event in sink.events:
        t = event.timestamp.timestamp() - t0
        if isinstance(event, ActivityEvent):
            label = event.label.value
            if label != previous:
                result.runs.append(f"{t:.1f}s {label}")
                previous = label
            truth = truth_at(segments, t)
            if truth:
                result.activity_n += 1
                result.activity_ok += label in truth
        elif isinstance(event, AnomalyEvent):
            result.anomalies.append(f"{t:.1f}s {event.level.value} {event.flags}")
            if (
                "focused_work" in truth_at(segments, t)
                and LEVEL_RANK[event.level] > LEVEL_RANK[SeverityLevel(result.focused_max_level)]
            ):
                result.focused_max_level = event.level.value

    for ts, sig in signals:
        truth = truth_at(segments, ts - t0)
        for label in truth:
            if label in SIGNAL_CHECKS:
                name, check = SIGNAL_CHECKS[label]
                result.signal_hits[name][0] += check(sig)
                result.signal_hits[name][1] += 1
        if truth == ["focused_work"]:
            for name, check in FALSE_POSITIVE_CHECKS.items():
                result.false_pos[name][0] += check(sig)
                result.false_pos[name][1] += 1
    return result


def _pct(pair: list[int]) -> str:
    return f"{pair[0] / pair[1]:.0%} ({pair[0]}/{pair[1]})" if pair[1] else "n/a"


def render(results: list[ClipResult], profile: str) -> str:
    ok = sum(r.activity_ok for r in results)
    n = sum(r.activity_n for r in results)
    lines = [
        f"# Pipeline evaluation ({profile})",
        "",
        f"**Overall activity accuracy: {ok / max(n, 1):.1%} ({ok}/{n})**",
        "",
        "| Clip | Activity acc | Max level during focused_work | Error |",
        "|---|---|---|---|",
    ]
    for r in results:
        acc = f"{r.activity_ok / max(r.activity_n, 1):.0%} ({r.activity_ok}/{r.activity_n})"
        lines.append(f"| {r.clip} | {acc} | {r.focused_max_level} | {r.error or ''} |")
    signal_totals: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    fp_totals: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for r in results:
        for k, (a, b) in r.signal_hits.items():
            signal_totals[k][0] += a
            signal_totals[k][1] += b
        for k, (a, b) in r.false_pos.items():
            fp_totals[k][0] += a
            fp_totals[k][1] += b
    lines += ["", "## Signal recall on target segments (per frame)", "", "| Signal | Recall |", "|---|---|"]
    lines += [f"| {k} | {_pct(v)} |" for k, v in sorted(signal_totals.items())]
    lines += [
        "",
        "## False-positive rate on focused_work (per frame)",
        "",
        "| Signal | FP rate |",
        "|---|---|",
    ]
    lines += [f"| {k} | {_pct(v)} |" for k, v in sorted(fp_totals.items())]
    lines += ["", "## Per clip", ""]
    for r in results:
        lines += [
            f"### {r.clip}",
            f"* predicted runs: {' | '.join(r.runs) or 'none'}",
            f"* anomalies: {'; '.join(r.anomalies) or 'none'}",
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--videos", type=Path, default=Path("data/sample_videos"))
    parser.add_argument("--profile", default="exam_strict")
    parser.add_argument("--clips", nargs="*", help="subset of clip file names")
    parser.add_argument("--out", type=Path, help="write the markdown report here")
    parser.add_argument("--json", type=Path, help="write machine-readable totals here")
    args = parser.parse_args()

    settings = get_settings()
    profile = load_builtin_profiles(settings.rules_dir)[args.profile]
    labels = load_labels(args.videos / "labels.csv")
    clips = [c for c in sorted(labels) if not args.clips or c in args.clips]
    results = [
        evaluate_clip(args.videos / c, labels[c], settings, profile)
        for c in clips
        if (args.videos / c).exists()
    ]
    report = render(results, args.profile)
    print(report)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")
    if args.json:
        totals = {
            "activity_accuracy": sum(r.activity_ok for r in results)
            / max(sum(r.activity_n for r in results), 1),
            "clips": {
                r.clip: {
                    "activity_accuracy": r.activity_ok / max(r.activity_n, 1),
                    "focused_max_level": r.focused_max_level,
                    "signal_recall": {k: v[0] / v[1] for k, v in r.signal_hits.items() if v[1]},
                    "false_positive": {k: v[0] / v[1] for k, v in r.false_pos.items() if v[1]},
                }
                for r in results
            },
        }
        args.json.write_text(json.dumps(totals, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
