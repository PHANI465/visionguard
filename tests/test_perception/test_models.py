from collections.abc import Callable
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest
from ultralytics.utils import ASSETS

from backend.capture.sources import open_source
from backend.config import ROOT_DIR, Settings
from backend.core.types import Frame, HandActivity, Signals
from backend.perception.perceptor import DefaultPerceptor
from scripts.evaluate_pipeline import load_labels, truth_at
from tests.clips import require_clip

pytestmark = pytest.mark.models


def require_models(settings: Settings) -> None:
    required = (
        "pose_landmarker_full.task",
        "face_landmarker.task",
        "hand_landmarker.task",
        "yolov8n_openvino_model",
    )
    missing = [name for name in required if not (settings.models_dir / name).exists()]
    if missing:
        pytest.skip(f"Run scripts/download_models.py; missing {', '.join(missing)}")


def test_real_cpu_inference() -> None:
    settings = Settings(object_backend="openvino")
    require_models(settings)
    bgr = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
    assert bgr is not None
    image = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
    with closing(DefaultPerceptor(settings)) as p:
        result = p.process(Frame(image, 0, "ultralytics-bus", 0))
        assert not any(p.failures.values())
        assert result.objects.person_count >= 1
        assert result.pose.persons


@lru_cache(maxsize=8)
def replay(name: str) -> list[tuple[list[str], Signals]]:
    directory = ROOT_DIR / "data/sample_videos"
    segments = load_labels(directory / "labels.csv")[name + ".mp4"]
    settings = Settings()
    rows = []
    with (
        closing(
            open_source("file", str(require_clip(name + ".mp4")), settings.target_fps, settings)
        ) as source,
        closing(DefaultPerceptor(settings)) as model,
    ):
        start = float(getattr(source, "_opened_ts", 0))
        for frame in iter(source.read, None):
            t = frame.timestamp - start
            rows.append((truth_at(segments, t), model.process(frame).signals))
            assert not any(model.failures.values())
        assert t + 2 / settings.target_fps >= max(end for _, end, _ in segments)
    return rows


@pytest.mark.parametrize(
    ("name", "label", "signal", "minimum"),
    [
        ("book", "reading", "book_visible", 0.70),
        ("look_away", "looking_away", "gaze_off_screen", 0.85),
        ("absent", "absent", "no_person", 0.95),
        ("talking", "talking", "pose_present", 0.98),
    ],
)
def test_recorded_signal(name: str, label: str, signal: str, minimum: float) -> None:
    rows = [s for truth, s in replay(name) if label in truth]
    assert rows
    hits = sum(
        (not s.pose_present and s.person_count == 0) if signal == "no_person" else bool(getattr(s, signal))
        for s in rows
    )
    assert hits / len(rows) >= minimum, (name, signal, hits, len(rows))


@pytest.mark.parametrize(
    ("name", "minimum"),
    # Lead decision 2026-12-03 (A2 report): idle.mp4 was improvised (03-DATA.md) and gets the
    # same reduced bar as its activity target in the B2 brief; the scripted clip keeps 80%.
    [("phone", 0.80), ("idle", 0.55)],
)
def test_recorded_phone_recall(name: str, minimum: float) -> None:
    rows = [s for truth, s in replay(name) if "phone_use" in truth]
    assert sum(s.phone_visible for s in rows) >= minimum * len(rows) > 0


def test_recorded_multiple_people() -> None:
    rows = [
        s for name in ("talking", "second_person") for truth, s in replay(name) if "multiple_people" in truth
    ]
    assert sum(s.person_count >= 2 for s in rows) >= 0.90 * len(rows) > 0


def test_recorded_book_alarms() -> None:
    from backend.anomaly.profiles import load_builtin_profiles
    from backend.config import get_settings
    from scripts.evaluate_pipeline import evaluate_clip

    settings = get_settings()
    directory = ROOT_DIR / "data/sample_videos"
    result = evaluate_clip(
        require_clip("book.mp4"),
        load_labels(directory / "labels.csv")["book.mp4"],
        settings,
        load_builtin_profiles(settings.rules_dir)["exam_strict"],
    )
    assert not result.error
    assert all("second_person" not in line and "multiple_faces" not in line for line in result.anomalies)


def test_recorded_focused_false_positives() -> None:
    directory = ROOT_DIR / "data/sample_videos"
    rows = [
        s
        for clip in load_labels(directory / "labels.csv")
        for truth, s in replay(Path(clip).stem)
        if truth == ["focused_work"]
    ]
    assert rows
    assert sum(s.phone_visible for s in rows) <= 0.02 * len(rows)
    assert sum(s.person_count >= 2 for s in rows) <= 0.01 * len(rows)
    assert sum(s.gaze_off_screen for s in rows) <= 0.05 * len(rows)
    assert sum(not s.pose_present for s in rows) <= 0.02 * len(rows)


def longest_run(name: str, hit: Callable[[Signals], bool]) -> float:
    """Longest continuous stretch, in seconds at the 5 fps replay rate, where ``hit`` holds."""
    best = run = 0
    for _, signals in replay(name):
        run = run + 1 if hit(signals) else 0
        best = max(best, run)
    return best / Settings().target_fps


HAND_CLIPS = ("focused", "book", "look_away", "talking", "second_person", "idle", "absent")


def test_recorded_hand_signals() -> None:
    """W4 P3 rules on the sample clips: the phone.mp4 call (41.5-48.5 s, phone held to the ear)
    keeps a hand at the ear long enough for phone_hidden_at_ear (3 s). Nothing else lasts long
    enough to fire a hand rule. Chin rests and a face read as a hand were the false leads."""
    assert longest_run("phone", lambda s: s.ear_grip) >= 5.0
    for name in HAND_CLIPS:
        assert longest_run(name, lambda s: s.ear_grip) < 3.0, name
        assert longest_run(name, lambda s: s.hand_activity == HandActivity.SCROLLING) < 3.0, name
        assert longest_run(name, lambda s: s.rude_gesture) < 1.0, name
    # idle.mp4 40-52 s is "reaching" below the desk, head down: the hands_hidden_down case.
    for name in ("focused", "book"):
        assert longest_run(name, lambda s: s.hands_hidden_down) < 8.0, name
