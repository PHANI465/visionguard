"""Score perception directly against local clip labels or the independent OEP webcam annotations."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from evaluate_pipeline import FALSE_POSITIVE_CHECKS, SIGNAL_CHECKS, load_labels, truth_at

from backend.capture.sources import FileSource
from backend.config import ROOT_DIR, Settings
from backend.core.features import FEATURE_SCHEMA_VERSION
from backend.core.types import FusedFeatures, Signals
from backend.perception.perceptor import DefaultPerceptor

REPORTS = ROOT_DIR / "docs/plan/reports"
OEP_ROOT = Path(r"data\external\oep\OEP database")
OEP_TYPES = {
    1: "Printed material",
    2: "Conversation in room",
    3: "Internet use",
    4: "Telephone conversation",
    5: "Phone or other device",
}
OEP_SIGNALS = ("phone_visible", "book_visible", "person_count>=2", "gaze_off_screen")
Segments = list[tuple[float, float, str]]


@dataclass
class Rate:
    hits: int = 0
    frames: int = 0

    def add(self, value: bool) -> None:
        self.hits += int(value)
        self.frames += 1

    def __str__(self) -> str:
        return (
            f"{self.hits / self.frames:.2%} ({self.hits}/{self.frames})" if self.frames else "n/a (0 frames)"
        )


@dataclass
class ClipScores:
    recall: dict[str, Rate] = field(default_factory=lambda: defaultdict(Rate))
    fp: dict[str, Rate] = field(default_factory=lambda: defaultdict(Rate))
    latency: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))


def observations(path: Path, fps: float, settings: Settings) -> Iterator[tuple[float, FusedFeatures]]:
    with (
        closing(FileSource(str(path), fps, settings)) as source,
        closing(DefaultPerceptor(settings)) as model,
    ):
        source.open()
        for frame in iter(source.read, None):
            fused = model.process(frame)
            if any(model.failures.values()):
                raise RuntimeError(f"Branch failure on {path.name} frame {frame.sequence}: {model.failures}")
            yield frame.timestamp - source._opened_ts, fused


def signal_values(s: Signals) -> dict[str, bool]:
    return {
        "phone_visible": s.phone_visible,
        "book_visible": s.book_visible,
        "person_count>=2": s.person_count >= 2,
        "gaze_off_screen": s.gaze_off_screen,
        "no_pose": not s.pose_present,
    }


def evaluate_clip(path: Path, segments: Segments, settings: Settings, cache: Path, totals: ClipScores) -> str:
    seconds: dict[int, list[Signals]] = defaultdict(list)
    vectors, labels, times = [], [], []
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / path.stem
        with staged.with_suffix(".jsonl").open("w", encoding="utf-8") as sidecar:
            for t, fused in observations(path, settings.target_fps, settings):
                truth = truth_at(segments, t)
                sig = fused.signals
                for label in truth:
                    if label in SIGNAL_CHECKS:
                        key, predicate = SIGNAL_CHECKS[label]
                        totals.recall[key].add(predicate(sig))
                if truth == ["focused_work"]:
                    for key, predicate in FALSE_POSITIVE_CHECKS.items():
                        totals.fp[key].add(predicate(sig))
                for stage, ms in fused.latency_ms.items():
                    totals.latency[stage].append(ms)
                seconds[int(t)].append(sig)
                vectors.append(fused.vector)
                # B's reader accepts one activity. Preserve all simultaneous labels on the same JSONL row.
                labels.append(truth[0] if truth else "")
                times.append(fused.timestamp)
                row = {
                    "timestamp": fused.timestamp,
                    "signals": sig.to_dict(),
                    "labels": truth,
                    "position_s": t,
                    "poses": len(fused.pose.persons),
                    "yolo_persons": fused.objects.person_count,
                }
                sidecar.write(json.dumps(row) + "\n")
        if not vectors:
            raise ValueError(f"Empty clip: {path}")
        if t + 2 / settings.target_fps < max(end for _, end, _ in segments):
            raise RuntimeError(f"Decoder stopped before the last label in {path.name} at {t:.2f} s")
        np.savez_compressed(
            staged.with_suffix(".npz"),
            vectors=np.stack(vectors),
            labels=labels,
            timestamps=times,
            schema_version=FEATURE_SCHEMA_VERSION,
        )
        for ext in (".jsonl", ".npz"):
            staged.with_suffix(ext).replace((cache / path.stem).with_suffix(ext))
    lines = [
        f"## {path.name}",
        "",
        "| Second | Labels in interval | Frames | Phone | Book | ≥2 people | Gaze off | No pose |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sec, rows in seconds.items():
        interval_labels = ", ".join(lab for st, en, lab in segments if st < sec + 1 and en > sec)
        values = np.sum([list(signal_values(s).values()) for s in rows], axis=0)
        lines.append(f"| {sec} | {interval_labels} | {len(rows)} | " + " | ".join(map(str, values)) + " |")
    return "\n".join(lines)


def local_report(directory: Path, cache: Path, settings: Settings) -> str:
    totals = ClipScores()
    tables = []
    for name, segments in sorted(load_labels(directory / "labels.csv").items()):
        tables.append(evaluate_clip(directory / name, segments, settings, cache, totals))
        print(f"Scored and cached {name}", flush=True)
    lines = [
        "# Perception evaluation",
        "",
        f"Sample rate {settings.target_fps:g} FPS. Counts use labeled frames.",
        "",
        "| Measurement | Signal | Rate |",
        "|---|---|---:|",
    ]
    for desc, rates in (("Target recall", totals.recall), ("Focused false positives", totals.fp)):
        lines.extend(f"| {desc} | {name} | {rate} |" for name, rate in sorted(rates.items()))
    lines.extend(["", "| Stage, including first frames | p50 ms | p95 ms | Max ms |", "|---|---:|---:|---:|"])
    for name, ms in totals.latency.items():
        lines.append(f"| {name} | {np.median(ms):.2f} | {np.percentile(ms, 95):.2f} | {max(ms):.2f} |")
    lines.extend(["", "Per-second cells count sampled frames with each signal. Gaps have empty labels.", ""])
    return "\n".join(lines) + "\n\n".join(tables) + "\n"


def oep_intervals(path: Path) -> list[tuple[int, int, int]]:
    def second(value: str) -> int:
        mm, ss = divmod(int(value), 100)
        if not 0 <= ss < 60 or mm < 0:
            raise ValueError(f"Invalid MMSS {value!r} in {path}")
        return 60 * mm + ss

    intervals = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            start, end, kind = line.split()
            # OEP annotations mark whole seconds, inclusive of the labeled final second.
            intervals.append((second(start), second(end) + 1, int(kind)))
    return intervals


def score_subject(subject: Path, fps: float, settings: Settings) -> dict[int, dict[str, Rate]]:
    counts: dict[int, dict[str, Rate]] = defaultdict(lambda: defaultdict(Rate))
    (webcam,) = subject.glob("*1.avi")
    intervals = oep_intervals(subject / "gt.txt")
    cap = cv2.VideoCapture(str(webcam))
    try:
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    last = -1.0
    for position, fused in observations(webcam, fps, settings):
        active = {kind for start, end, kind in intervals if start <= position < end}
        values = signal_values(fused.signals)
        for kind in active or {0}:
            for key in OEP_SIGNALS:
                counts[kind][key].add(values[key])
        last = position
    if last < 0 or last + 1.01 / fps < duration:
        raise RuntimeError(f"Incomplete video {subject.name}: ended at {last:.2f} of {duration:.2f} s")
    return counts


def oep_report(root: Path, fps: float, settings: Settings) -> str:
    counts: dict[int, dict[str, Rate]] = defaultdict(lambda: defaultdict(Rate))
    subjects = sorted(root.glob("subject*"), key=lambda p: int(p.name.removeprefix("subject")))
    if not subjects:
        raise ValueError(f"No OEP subjects found under {root}")
    # One runtime per video bounds native OpenVINO/MediaPipe allocator growth across all 24 sessions.
    with TemporaryDirectory(dir=settings.models_dir) as temp:
        result_file = Path(temp) / "counts.json"
        for subject in subjects:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--subject",
                    str(subject),
                    "--oep-fps",
                    str(fps),
                    "--out",
                    str(result_file),
                ],
                check=True,
            )
            for kind, row in json.loads(result_file.read_text(encoding="utf-8")).items():
                for key, (hits, frames) in row.items():
                    rate = counts[int(kind)][key]
                    rate.hits += hits
                    rate.frames += frames
            print(f"Scored {subject.name}", flush=True)
    lines = [
        "# OEP webcam generalization",
        "",
        f"{len(subjects)} sessions sampled at {fps:g} FPS. "
        "Outside refers to seconds outside every annotated interval. A frame can have multiple codes.",
        "",
        "Figure 9 supplies the five published codes. [Atoum et al., IEEE Transactions on Multimedia]"
        "(https://cvlab.cse.msu.edu/pdfs/Atoum_Chen_Liu_Hsu_Liu_OEP.pdf#page=9)",
        "",
        "| Interval | Phone | Book | ≥2 people | Gaze off |",
        "|---|---:|---:|---:|---:|",
    ]
    for kind in sorted(set(counts) | set(OEP_TYPES)):
        label = f"{kind} · {OEP_TYPES.get(kind, 'unmapped in paper')}" if kind else "Outside all intervals"
        lines.append(f"| {label} | " + " | ".join(str(counts[kind][key]) for key in OEP_SIGNALS) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=ROOT_DIR / "data/sample_videos")
    parser.add_argument("--cache", type=Path, default=ROOT_DIR / "data/training/clips")
    parser.add_argument("--oep", action="store_true")
    parser.add_argument("--oep-root", type=Path, default=OEP_ROOT)
    parser.add_argument("--oep-fps", type=float, default=1)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--subject", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    settings = Settings()
    if args.subject:
        counts = score_subject(args.subject, args.oep_fps, settings)
        args.out.write_text(
            json.dumps({k: {n: [r.hits, r.frames] for n, r in row.items()} for k, row in counts.items()}),
            encoding="utf-8",
        )
        return
    stem = "oep" if args.oep else "perception-eval"
    path = args.out or REPORTS / f"{stem}-{date.today().isoformat()}.md"
    report = (
        oep_report(args.oep_root, args.oep_fps, settings)
        if args.oep
        else local_report(args.videos, args.cache, settings)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
