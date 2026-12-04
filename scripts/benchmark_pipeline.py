"""Measure the configured CPU pipeline with live or file frames."""

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import psutil

from backend.capture.sources import open_source
from backend.config import ROOT_DIR, Settings
from backend.core.protocols import SourceError
from backend.core.types import SourceType
from backend.objects.detector import model_path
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
        dropped_start = int(getattr(source, "dropped_frames", 0))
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
        dropped = int(getattr(source, "dropped_frames", 0)) - dropped_start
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--fps", type=float, default=5)
    parser.add_argument("--compare-backends", action="store_true")
    args = parser.parse_args()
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
