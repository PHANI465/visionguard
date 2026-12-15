"""Regressions against actual video features and independently annotated intervals."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from backend.activity.clips import ClipScore, clip_labels, replay
from backend.activity.heuristic import HeuristicActivityClassifier
from backend.activity.recordings import Recording, load_recording
from backend.anomaly.profiles import load_builtin_profiles
from backend.anomaly.scorer import HybridAnomalyScorer
from backend.config import get_settings
from backend.core.types import ActivityLabel as Label
from backend.core.types import SeverityLevel
from backend.tracking.cache import perception_fingerprint
from scripts.collect_training_data import collect
from tests.clips import require_clip

pytestmark = pytest.mark.models
VIDEOS = get_settings().data_dir / "sample_videos"
CACHE = get_settings().data_dir / "training" / "clips"
LABELS = clip_labels(VIDEOS / "labels.csv")


def cache_file(clip: str) -> Path:
    return CACHE / Path(clip).with_suffix(".npz").name


def fresh(path: Path, fingerprint: str) -> bool:
    """The clip's cached perception exists and came from this code, these settings and libraries."""
    if not path.is_file() or not path.with_suffix(".jsonl").is_file():
        return False
    with np.load(path, allow_pickle=False) as data:
        return "perception_fingerprint" in data and str(data["perception_fingerprint"]) == fingerprint


@lru_cache
def cached(clip: str) -> Recording:
    path = cache_file(clip)
    fingerprint = perception_fingerprint(get_settings())
    # Missing, or made by older code, models or libraries: rebuild this clip only, so each test's
    # share of a full rebuild stays inside the per-test timeout.
    if not fresh(path, fingerprint):
        collect(
            argparse.Namespace(
                from_video=require_clip(clip), labels=VIDEOS / "labels.csv", out=CACHE, subject=None
            )
        )
    return load_recording(path, expected_fingerprint=fingerprint)


@lru_cache
def scored(clip: str) -> ClipScore:
    settings = get_settings()
    profile = load_builtin_profiles(settings.rules_dir)["exam_strict"]
    return replay(cached(clip), LABELS[clip], HeuristicActivityClassifier(), HybridAnomalyScorer(profile))


@pytest.mark.parametrize("clip", sorted(LABELS))
def test_no_elevated_focused_events(clip: str) -> None:
    result = scored(clip)
    assert result.total > 0
    assert result.focused_max in (SeverityLevel.NONE, SeverityLevel.LOW)


def test_desk_activities_on_video() -> None:
    result = scored("book.mp4")
    for label in (Label.READING, Label.WRITING):
        start, end, _ = next(row for row in LABELS["book.mp4"] if row[2] == label)
        hits = [t for t, predicted in result.predictions if start <= t < end and predicted == label]
        assert hits
        assert hits[0] <= start + 2
    assert result.correct / result.total >= 0.7


def test_sustained_looking_away_on_video() -> None:
    result = scored("look_away.mp4")
    assert result.correct / result.total >= 0.7
    assert any(4 <= ts < 52 and "looking_away" in e.flags for ts, e in result.events)


def test_phone_response_to_observed_hand_contact() -> None:
    record = cached("phone.mp4")
    result = scored("phone.mp4")
    t = record.timestamps - record.timestamps[0]
    contact = next(
        float(ts) for ts, s in zip(t, record.signals(), strict=True) if ts >= 27 and s.phone_near_hand
    )
    assert any(contact <= ts <= contact + 2 and label == Label.PHONE_USE for ts, label in result.predictions)
    assert any(contact <= ts <= contact + 3 and e.level == SeverityLevel.HIGH for ts, e in result.events)


def test_presence_transitions_on_video() -> None:
    people = scored("second_person.mp4")
    assert any(24 <= ts <= 26 and label == Label.MULTIPLE_PEOPLE for ts, label in people.predictions)
    # W4: exam_strict's second_person needs 3 s of evidence (paper false positives), so the alert
    # window is the visitor's entry at 24 s + 3 s persistence + the previous 2 s allowance.
    assert any(
        24 <= ts <= 29 and e.level in (SeverityLevel.MEDIUM, SeverityLevel.HIGH) for ts, e in people.events
    )
    absent = scored("absent.mp4")
    assert any(16 <= ts <= 23 and "absent" in e.flags for ts, e in absent.events)
    assert any(37 <= ts <= 39 and label == Label.FOCUSED_WORK for ts, label in absent.predictions)


def test_csv_multilabel_and_unscored_gaps() -> None:
    # Reuse genuine signals; the score must follow the supplied labels even when they overlap.
    record = cached("talking.mp4")
    result = scored("talking.mp4")
    segments = LABELS["talking.mp4"]
    expected = [(label, {truth for a, b, truth in segments if a <= t < b}) for t, label in result.predictions]
    assert result.total == sum(bool(truth) for _, truth in expected)
    assert result.correct == sum(label in truth for label, truth in expected)
    assert any(len(truth) == 2 for _, truth in expected)
    assert np.all(np.diff(record.timestamps) > 0)
