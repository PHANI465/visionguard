"""Keep the offline tracker input cache in one process until explicitly closed."""

import argparse
import importlib
import json
from pathlib import Path
from time import sleep

from backend.activity.clips import clip_labels
from backend.config import get_settings
from backend.objects.region import _encoder
from backend.tracking.replay_inputs import capture_inputs

RELOAD = (
    "backend.tracking.association",
    "backend.tracking.people",
    "backend.tracking.phone",
    "backend.objects.region",
    "backend.objects.detector",
    "backend.perception.fusion",
    "backend.perception.perceptor",
    "scripts.score_tracking_inputs",
)


def publish(path: Path, payload: object) -> None:
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    control = parser.parse_args().control
    settings = get_settings()
    videos = settings.data_dir / "sample_videos"
    paths = [videos / name for name in sorted(clip_labels(videos / "labels.csv"))]
    cache = capture_inputs(paths, settings)
    _encoder.cache_clear()
    publish(control / "ready.json", cache.manifest())
    request = control / "request.json"
    try:
        while True:
            if not request.is_file():
                sleep(0.2)
                continue
            options = json.loads(request.read_text(encoding="utf-8"))
            request.unlink()
            if options.get("close"):
                return
            try:
                for module in RELOAD:
                    importlib.reload(importlib.import_module(module))
                scorer = importlib.import_module(RELOAD[-1])
                result = scorer.replay(cache, settings, videos, options)
                publish(control / "result.json", result)
            except Exception as exc:
                publish(control / "result.json", {"error": str(exc), "type": type(exc).__name__})
    finally:
        cache.close()
        publish(control / "closed.json", {"closed": True})


if __name__ == "__main__":
    main()
