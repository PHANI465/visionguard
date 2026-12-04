"""Measure the configured CPU pipeline with live or file frames."""

import argparse
import subprocess
import sys
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from functools import partial
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import psutil

from backend.capture.sources import FileSource, open_source
from backend.config import ROOT_DIR, Settings
from backend.core.protocols import SourceError
from backend.core.types import Frame, ObjectClass, SourceType
from backend.objects.detector import YoloObjectDetector, model_path
from backend.perception.perceptor import DefaultPerceptor


def measure(source_id: str, duration: float, fps: float, settings: Settings) -> str:
    kind = SourceType.WEBCAM if source_id.isdecimal() else SourceType.FILE
    process = psutil.Process()
    timings: dict[str, list[float]] = defaultdict(list)
    peak_rss = 0
    with (
        closing(open_source(kind, source_id, fps, settings)) as source,
        closing(DefaultPerceptor(settings)) as perceptor,
    ):
        first = source.read(timeout_s=5)
        if first is None:
            raise SourceError("No warm-up frame received within five seconds")
        cold = perceptor.process(first)
        if any(perceptor.failures.values()):
            raise RuntimeError(f"Warm-up failed: {perceptor.failures}")
        dropped_start = int(getattr(source, "frames_dropped", 0))
        process.cpu_percent()
        start = perf_counter()
        while (remaining := duration - (perf_counter() - start)) > 0:
            frame = source.read(timeout_s=min(1.0, remaining))
            if frame is None:
                if source.exhausted:
                    break
                continue
            fused = perceptor.process(frame)
            for stage, latency in fused.latency_ms.items():
                timings[stage].append(latency)
            peak_rss = max(peak_rss, process.memory_info().rss)
        elapsed = perf_counter() - start
        cpu = process.cpu_percent()
        failures = perceptor.failures
        dropped = int(getattr(source, "frames_dropped", 0)) - dropped_start
    count = len(timings["total"])
    if not count or any(failures.values()):
        raise RuntimeError(f"Invalid run with {count} measured frames and branch failures {failures}")
    rows = [
        f"Model `{model_path(settings).name}`. Input {first.width} × {first.height}.",
        f"Warm-up frame took {cold.latency_ms['total']:.1f} ms, measured separately.",
        f"Processed {count} frames in {elapsed:.2f} s ({count / elapsed:.2f} FPS). "
        f"Dropped {dropped} source frames.",
        f"Process CPU averaged {cpu:.1f}% (one logical CPU = 100%). "
        f"Peak sampled RSS was {peak_rss / 2**20:.1f} MiB.",
        "| Stage | p50 ms | p95 ms | Max ms |\n| --- | ---: | ---: | ---: |",
    ]
    for stage, values in timings.items():
        p50, p95 = np.percentile(values, [50, 95])
        rows[-1] += f"\n| {stage} | {p50:.2f} | {p95:.2f} | {max(values):.2f} |"
    return "\n\n".join(rows)


def detector_matrix(settings: Settings, sample_fps: float, out: Path, candidate: str | None = None) -> None:
    """Uniformly sample all eight clips once, then replay identical RGB inputs for each static IR."""
    from download_models import CANDIDATES
    from evaluate_pipeline import load_labels, truth_at

    directory = ROOT_DIR / "data/sample_videos"
    if candidate is None:
        reports: list[str] = []
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=settings.models_dir) as temp:
            for model in CANDIDATES:
                for size in (480, 640):
                    for precision in ("fp16", "int8"):
                        stem = f"{model}_{size}_{precision}"
                        part = Path(temp) / (stem + ".md")
                        subprocess.run(
                            [
                                sys.executable,
                                __file__,
                                "--detector-matrix",
                                str(part),
                                "--matrix-fps",
                                str(sample_fps),
                                "--matrix-candidate",
                                stem,
                            ],
                            check=True,
                        )
                        lines = part.read_text(encoding="utf-8").splitlines()
                        if not reports:
                            reports.extend(lines[:-1])
                        reports.append(lines[-1])
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_text("\n".join(reports) + "\n", encoding="utf-8")
        return
    batches: list[list[tuple[Frame, list[str]]]] = []
    for name, segments in sorted(load_labels(directory / "labels.csv").items()):
        with closing(FileSource(str(directory / name), sample_fps, settings)) as source:
            source.open()
            t0 = float(source._opened_ts)
            batches.append([(f, truth_at(segments, f.timestamp - t0)) for f in iter(source.read, None)])
    lines = [
        "# CPU detector comparison",
        "",
        f"All labeled clips, uniformly sampled at {sample_fps:g} FPS. "
        "Raw YOLO class recall precedes any secondary recognition. Latency includes all concurrent branches. "
        "One initialization frame per clip is excluded from latency only.",
        "",
        "| Model | Input | Precision | Phone recall | Book recall | Total p95 ms | Object p95 ms |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for model in CANDIDATES:
        for size in (480, 640):
            for precision in ("fp16", "int8"):
                stem = f"{model}_{size}_{precision}"
                if stem != candidate:
                    continue
                config = settings.model_copy(
                    update={"object_model": stem, "object_imgsz": size, "object_backend": "openvino"}
                )
                model_path(config)
                phone: list[bool] = []
                book: list[bool] = []
                total: list[float] = []
                objects: list[float] = []
                for batch in batches:
                    with closing(
                        DefaultPerceptor(
                            config,
                            object_factory=partial(YoloObjectDetector, config, regional=False),
                        )
                    ) as perceptor:
                        for frame, truth in batch:
                            fused = perceptor.process(frame)
                            if any(perceptor.failures.values()):
                                raise RuntimeError(f"{stem}: {perceptor.failures}")
                            labels = {d.label for d in fused.objects.detections}
                            if "phone_use" in truth:
                                phone.append(ObjectClass.PHONE in labels)
                            if "reading" in truth:
                                book.append(ObjectClass.BOOK in labels)
                            if frame.sequence:
                                total.append(fused.latency_ms["total"])
                                objects.append(fused.latency_ms["objects"])
                row = (
                    f"| {model} | {size} | {precision} | {sum(phone)}/{len(phone)} | "
                    f"{sum(book)}/{len(book)} | "
                    f"{np.percentile(total, 95):.2f} | {np.percentile(objects, 95):.2f} |"
                )
                lines.append(row)
                print(row, flush=True)
                out.parent.mkdir(exist_ok=True, parents=True)
                out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--fps", type=float, default=5)
    parser.add_argument("--compare-backends", action="store_true")
    parser.add_argument("--detector-matrix", type=Path, metavar="REPORT")
    parser.add_argument("--matrix-fps", type=float, default=0.5)
    parser.add_argument("--matrix-candidate", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.detector_matrix:
        detector_matrix(Settings(), args.matrix_fps, args.detector_matrix, args.matrix_candidate)
        return
    if args.duration <= 0 or args.fps <= 0:
        parser.error("duration and fps must be positive")
    settings = Settings()
    backends = ("torch", "openvino") if args.compare_backends else (settings.object_backend,)
    now = datetime.now(ZoneInfo("America/Phoenix"))
    report = [
        f"# Perception benchmark, {now:%Y-%m-%d %H:%M %Z}",
        f"Source `{args.source}`, {args.duration:g} s per backend, target {args.fps:g} FPS.",
    ]
    failed = False
    for backend in backends:
        report.append(f"## {backend}")
        try:
            report.append(
                measure(
                    args.source,
                    args.duration,
                    args.fps,
                    settings.model_copy(update={"object_backend": backend}),
                )
            )
        except (SourceError, RuntimeError, FileNotFoundError) as exc:
            failed = True
            report.append(f"Measurement unavailable. {exc}")
    output = "\n\n".join(report) + "\n"
    path: Path = ROOT_DIR / "docs" / "plan" / "reports" / f"benchmark-{now:%Y%m%d-%H%M}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(output, encoding="utf-8")
    print(output)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
