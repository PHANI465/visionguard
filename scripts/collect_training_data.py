"""Record timestamped features and synchronized signal rows for activity training."""

import argparse
import csv
import json
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from backend.config import get_settings
from backend.core.features import FEATURE_SCHEMA_VERSION
from backend.core.types import ActivityLabel, SourceType
from backend.tracking.cache import perception_fingerprint


def read_intervals(path: Path, clip: str | None = None) -> list[tuple[float, float, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = sorted(
            (float(r["start_s"]), float(r["end_s"]), ActivityLabel(r["label"]).value)
            for r in csv.DictReader(handle)
            if not r.get("file") or clip is None or r["file"] == clip
        )
    for start, end, _ in rows:
        if not (0 <= start < end and np.isfinite(end)):
            raise ValueError("Label intervals must be finite, nonnegative and increasing")
    return rows


def collect(args: argparse.Namespace) -> Path:
    from backend.capture.sources import open_source
    from backend.perception.draw import draw_overlay
    from backend.perception.perceptor import build_perceptor

    settings = get_settings()
    offline = args.from_video is not None
    if offline != (args.labels is not None):
        raise ValueError("Supply --from-video and --labels together")
    subject = args.subject or (Path(args.from_video).stem if offline else None)
    if not subject or Path(subject).name != subject or subject in (".", ".."):
        raise ValueError("Subject must be a filename component")
    intervals = read_intervals(args.labels, Path(args.from_video).name) if offline else []
    vectors, labels, timestamps = [], [], []
    keys = dict(zip("1234567890", ActivityLabel, strict=True))
    selected = ActivityLabel.FOCUSED_WORK
    paused = False
    first_ts = None
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = Path(args.out) / (f"{subject}.npz" if offline and not args.subject else f"{subject}_{stamp}.npz")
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
                    label = next((name for start, end, name in intervals if start <= position < end), "")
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
            perception_fingerprint=perception_fingerprint(settings),
        )
        temporary.replace(path.with_suffix(".jsonl"))
        staged.replace(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0")
    parser.add_argument("--subject", help="Required for live recordings; omit for a clip-named offline cache")
    parser.add_argument("--out", type=Path, default=Path("data/training/activities"))
    parser.add_argument("--from-video", type=Path)
    parser.add_argument("--labels", type=Path)
    print(collect(parser.parse_args()))


if __name__ == "__main__":
    main()
