"""Record timestamped features and synchronized signal rows for activity training."""

import argparse
import csv
import json
from bisect import bisect_right
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from backend.config import get_settings
from backend.core.features import FEATURE_SCHEMA_VERSION
from backend.core.types import ActivityLabel, SourceType


def read_intervals(path: Path) -> list[tuple[float, float, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = sorted(
            (float(r["start_s"]), float(r["end_s"]), ActivityLabel(r["label"]).value)
            for r in csv.DictReader(handle)
        )
    last = 0.0
    for start, end, _ in rows:
        if not (last <= start < end and np.isfinite(end)):
            raise ValueError("Label intervals must be finite, nonnegative and non-overlapping")
        last = end
    return rows


def collect(args: argparse.Namespace) -> Path:
    from backend.capture.sources import open_source
    from backend.perception.draw import draw_overlay
    from backend.perception.perceptor import build_perceptor

    settings = get_settings()
    offline = args.from_video is not None
    if offline != (args.labels is not None):
        raise ValueError("Supply --from-video and --labels together")
    if not args.subject or Path(args.subject).name != args.subject or args.subject in (".", ".."):
        raise ValueError("Subject must be a filename component")
    intervals = read_intervals(args.labels) if offline else []
    starts = [row[0] for row in intervals]
    vectors, labels, timestamps = [], [], []
    keys = dict(zip("1234567890", ActivityLabel, strict=True))
    selected = ActivityLabel.FOCUSED_WORK
    paused = False
    first_ts = None
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path(args.out) / f"{args.subject}_{stamp}.npz"
    with ExitStack() as stack:
        source = open_source(
            SourceType.FILE if offline else SourceType.WEBCAM,
            str(args.from_video if offline else args.source),
            settings.target_fps,
            settings,
        )
        stack.callback(source.close)
        source.open()
        perceptor = build_perceptor(settings)
        stack.callback(perceptor.close)
        if not offline:
            stack.callback(cv2.destroyAllWindows)
        temporary = path.with_suffix(f".{uuid4().hex}.tmp")
        stack.callback(temporary.unlink, missing_ok=True)
        with temporary.open("x", encoding="utf-8") as signals:
            while True:
                frame = source.read()
                if frame is None:
                    if source.exhausted:
                        break
                    continue
                fused = perceptor.process(frame)
                if first_ts is None:
                    first_ts = fused.timestamp
                if offline:
                    position = fused.timestamp - first_ts
                    index = bisect_right(starts, position) - 1
                    label = intervals[index][2] if index >= 0 and position < intervals[index][1] else ""
                else:
                    display = cv2.cvtColor(draw_overlay(frame.image, fused, 0.0), cv2.COLOR_RGB2BGR)
                    caption = f"{selected.value}  {'PAUSED' if paused else ''}"
                    cv2.putText(display, caption, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    cv2.imshow("VisionGuard | 1..0 label | space pause | q quit", display)
                    key = chr(cv2.waitKey(1) & 255)
                    if key == "q":
                        break
                    if key == " ":
                        paused = not paused
                    selected = keys.get(key, selected)
                    if paused:
                        continue
                    label = selected.value
                vectors.append(fused.vector.copy())
                labels.append(label)
                timestamps.append(fused.timestamp)
                signals.write(
                    json.dumps({"timestamp": fused.timestamp, "signals": fused.signals.to_dict()}) + "\n"
                )
        if not vectors:
            raise ValueError("Recording contains no frames")
        staged = temporary.with_suffix(".npz")
        stack.callback(staged.unlink, missing_ok=True)
        np.savez_compressed(
            staged,
            vectors=np.stack(vectors),
            labels=labels,
            timestamps=timestamps,
            schema_version=FEATURE_SCHEMA_VERSION,
        )
        temporary.replace(path.with_suffix(".jsonl"))
        staged.replace(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0")
    parser.add_argument("--subject", required=True)
    parser.add_argument("--out", type=Path, default=Path("data/training/activities"))
    parser.add_argument("--from-video", type=Path)
    parser.add_argument("--labels", type=Path)
    print(collect(parser.parse_args()))


if __name__ == "__main__":
    main()
