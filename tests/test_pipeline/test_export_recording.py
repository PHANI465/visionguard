import csv
from datetime import UTC, datetime
from pathlib import Path

import pytest

from backend.pipeline.recording import RecordingGap, RecordingInfo
from scripts.export_recording import (
    ANOMALY_HEADER,
    LABEL_HEADER,
    Verdict,
    activity_rows,
    anomaly_rows,
    merge_csv,
    phone_rows,
)

T0 = 1_765_000_000.0
INFO = RecordingInfo(T0, 5, 500, 960, 540, "avc1", [RecordingGap(40.0, 100.0)])


def at(s: float) -> datetime:
    return datetime.fromtimestamp(T0 + s, UTC)


def v(
    key: str, kind: str, predicted: str, verdict: str, start: float, end: float | None, fix: str | None = None
) -> Verdict:
    return Verdict(key, kind, predicted, verdict, fix, at(start), at(end) if end is not None else None)


VERDICTS = [
    v("activity:0", "activity", "focused_work", "correct", 0, 20),
    v("activity:100", "activity", "phone_use", "wrong", 20, 30, fix="writing"),
    v("activity:150", "activity", "idle", "wrong", 30, 35),  # wrong, no correction: unknown
    v("activity:175", "activity", "talking", "correct", 35, None),  # still open: no end
    v("activity:200", "activity", "reading", "correct", 145, 150),  # after the 100 s cut at 40 s
    v("phone:ep1", "phone_episode", "calling", "correct", 21, 29),
    v("phone:ep2", "phone_episode", "texting", "wrong", 31, 33),
    v("anomaly:e1", "anomaly", "phone_call,phone_in_hand", "wrong", 22, 22),
]


def test_verdicts_become_clip_rows_on_video_time() -> None:
    assert activity_rows(INFO, VERDICTS) == [
        (0.0, 20.0, "focused_work"),
        (20.0, 30.0, "writing"),
        (45.0, 50.0, "reading"),
    ]
    assert phone_rows(INFO, VERDICTS, {"ep1": 1, "ep2": 2}) == [(21.0, 29.0, "A", "calling")]
    assert phone_rows(INFO, VERDICTS, {}) == []  # an episode the DB no longer has is skipped
    assert anomaly_rows(INFO, VERDICTS) == [(22.0, "phone_call;phone_in_hand", "wrong")]


def test_merge_replaces_only_this_clips_rows(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    assert merge_csv(path, LABEL_HEADER, "a.mp4", [(0, 5, "idle")]) == 1
    merge_csv(path, LABEL_HEADER, "b.mp4", [(1, 2, "reading")])
    merge_csv(path, LABEL_HEADER, "a.mp4", [(0, 9, "writing"), (9, 10, "idle")])
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows == [
        list(LABEL_HEADER),
        ["b.mp4", "1", "2", "reading"],
        ["a.mp4", "0", "9", "writing"],
        ["a.mp4", "9", "10", "idle"],
    ]
    with pytest.raises(ValueError, match="header"):
        merge_csv(path, ANOMALY_HEADER, "a.mp4", [])
