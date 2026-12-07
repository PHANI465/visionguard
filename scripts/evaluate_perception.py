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
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from backend.anomaly.profiles import load_builtin_profiles
from backend.capture.sources import FileSource
from backend.config import ROOT_DIR, Settings
from backend.core.features import FEATURE_SCHEMA_VERSION
from backend.core.types import Frame, FusedFeatures, ObjectClass, Signals
from backend.objects.detector import YoloObjectDetector
from backend.perception.perceptor import DefaultPerceptor
from scripts import evaluate_pipeline
from scripts.evaluate_pipeline import FALSE_POSITIVE_CHECKS, SIGNAL_CHECKS, load_labels, truth_at

REPORTS = ROOT_DIR / "docs/plan/reports"
OEP_ROOT = ROOT_DIR / "data" / "external" / "oep" / "OEP database"
OEP_TYPES = {
    1: "Printed material",
    2: "Conversation in room",
    3: "Internet use",
    4: "Telephone conversation",
    5: "Phone or other device",
}
OEP_SIGNALS = ("phone_visible", "book_visible", "person_count>=2", "gaze_off_screen")
OEP_PHONE_EXAMPLE_LIMIT = 4
OEP_PHONE_EXAMPLE_SPACING = 60.0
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


def observations(path: Path, fps: float, settings: Settings) -> Iterator[tuple[float, Frame, FusedFeatures]]:
    with (
        closing(FileSource(str(path), fps, settings)) as source,
        closing(DefaultPerceptor(settings)) as model,
    ):
        source.open()
        for frame in iter(source.read, None):
            fused = model.process(frame)
            if any(model.failures.values()):
                raise RuntimeError(f"Branch failure on {path.name} frame {frame.sequence}: {model.failures}")
            yield frame.timestamp - source._opened_ts, frame, fused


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
            for t, _, fused in observations(path, settings.target_fps, settings):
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


def ablation_report(directory: Path, settings: Settings, profile_name: str) -> str:
    """Run the lead's activity and alert evaluator with CLIP disabled for this process."""
    profile = load_builtin_profiles(settings.rules_dir)[profile_name]

    def without_region(config: Settings) -> DefaultPerceptor:
        return DefaultPerceptor(config, object_factory=partial(YoloObjectDetector, config, regional=False))

    with patch.object(evaluate_pipeline, "build_perceptor", without_region):
        results = [
            evaluate_pipeline.evaluate_clip(directory / name, segments, settings, profile)
            for name, segments in sorted(load_labels(directory / "labels.csv").items())
        ]
    rows = ["## Per-clip phone recall with CLIP disabled", "", "| Clip | Recall |", "|---|---:|"]
    for result in results:
        hits, frames = result.signal_hits.get("phone_visible", (0, 0))
        if frames:
            rows.append(f"| {result.clip} | {Rate(hits, frames)} |")
    return evaluate_pipeline.render(results, profile_name) + "\n" + "\n".join(rows) + "\n"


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


def write_phone_example(path: Path, frame: Frame, fused: FusedFeatures) -> bool:
    detections = [d for d in fused.objects.detections if d.label == ObjectClass.PHONE]
    if not detections:
        return False
    image = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR)
    for detection in detections:
        box = detection.bbox
        left, top = int(box.x1 * frame.width), int(box.y1 * frame.height)
        right, bottom = int(box.x2 * frame.width), int(box.y2 * frame.height)
        cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 255), 2)
        cv2.putText(
            image,
            f"{detection.confidence:.2f}",
            (left, max(15, top)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write OEP phone example to {path}")
    return True


def score_subject(
    subject: Path,
    fps: float,
    settings: Settings,
    phone_examples: Path | None = None,
) -> dict[int, dict[str, Rate]]:
    counts: dict[int, dict[str, Rate]] = defaultdict(lambda: defaultdict(Rate))
    (webcam,) = subject.glob("*1.avi")
    intervals = oep_intervals(subject / "gt.txt")
    cap = cv2.VideoCapture(str(webcam))
    try:
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    last = -1.0
    written = 0
    next_example = 0.0
    for position, frame, fused in observations(webcam, fps, settings):
        active = {kind for start, end, kind in intervals if start <= position < end}
        values = signal_values(fused.signals)
        for kind in active or {0}:
            for key in OEP_SIGNALS:
                counts[kind][key].add(values[key])
        if phone_examples and not active and written < OEP_PHONE_EXAMPLE_LIMIT and position >= next_example:
            destination = phone_examples / subject.name / f"{position:09.3f}s.jpg"
            if write_phone_example(destination, frame, fused):
                written += 1
                next_example = position + OEP_PHONE_EXAMPLE_SPACING
        last = position
    if last < 0 or last + 1.01 / fps < duration:
        raise RuntimeError(f"Incomplete video {subject.name}: ended at {last:.2f} of {duration:.2f} s")
    return counts


def oep_report(root: Path, fps: float, settings: Settings, phone_examples: Path | None = None) -> str:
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
                    *(["--oep-phone-examples", str(phone_examples)] if phone_examples else []),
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
    parser.add_argument("--no-region", action="store_true", help="run the end-to-end CLIP ablation on clips")
    parser.add_argument("--profile", default="exam_strict", help="profile for the end-to-end CLIP ablation")
    parser.add_argument("--oep-root", type=Path, default=OEP_ROOT)
    parser.add_argument("--oep-fps", type=float, default=1)
    parser.add_argument("--oep-phone-examples", type=Path, help="local folder for raw OEP phone box examples")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--subject", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.oep and args.no_region:
        parser.error("--no-region is the end-to-end clip ablation; run OEP separately")
    settings = Settings()
    if args.subject:
        counts = score_subject(args.subject, args.oep_fps, settings, args.oep_phone_examples)
        args.out.write_text(
            json.dumps({k: {n: [r.hits, r.frames] for n, r in row.items()} for k, row in counts.items()}),
            encoding="utf-8",
        )
        return
    stem = "oep" if args.oep else "ablation" if args.no_region else "perception-eval"
    path = args.out or REPORTS / f"{stem}-{date.today().isoformat()}.md"
    if args.oep:
        report = oep_report(args.oep_root, args.oep_fps, settings, args.oep_phone_examples)
    elif args.no_region:
        report = ablation_report(args.videos, settings, args.profile)
    else:
        report = local_report(args.videos, args.cache, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
