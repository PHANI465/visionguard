import json
import os
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from backend.config import Settings
from backend.core.events import PersonEvent, PhoneEpisodeEvent, ts_to_dt
from backend.core.testing import make_frame, make_fused
from backend.core.types import BBox, PhoneInteraction, PresenceState, TrackedPerson
from backend.tracking.appearance import HistogramEmbedder
from backend.tracking.cache import perception_fingerprint
from backend.tracking.scoring import Replay, ReplayFrame, ReplayPerson, read_truth, score_clip
from scripts import evaluate_tracking as evaluate


def fixture_replay() -> Replay:
    timestamp = 100.0
    person = ReplayPerson(person_id=1, seat=1, primary=True)
    session = uuid4()
    event_fields = {"person_id": 1, "frame_number": 0, "seat": 1, "is_primary": True, "session_id": session}
    appeared = PersonEvent(
        timestamp=ts_to_dt(100), event="appeared", state=PresenceState.PRESENT, **event_fields
    )
    left = PersonEvent(timestamp=ts_to_dt(104), event="left", state=PresenceState.ABSENT, **event_fields)
    ended = PhoneEpisodeEvent(
        session_id=session,
        timestamp=ts_to_dt(104),
        person_id=1,
        frame_number=4,
        event="ended",
        started_at=ts_to_dt(101),
        ended_at=ts_to_dt(104),
        duration_s=3,
        interaction=PhoneInteraction.TEXTING,
    )
    return Replay(
        fingerprint="fixture",
        frames=[
            ReplayFrame(timestamp=timestamp, people=[person]),
            ReplayFrame(
                timestamp=101, people=[person.model_copy(update={"phone": PhoneInteraction.TEXTING})]
            ),
            ReplayFrame(
                timestamp=103, people=[person.model_copy(update={"phone": PhoneInteraction.CALLING})]
            ),
            ReplayFrame(timestamp=104, people=[]),
            ReplayFrame(timestamp=105, people=[]),
        ],
        people=[appeared, left],
        episodes=[ended],
    )


def labels(root: Path) -> tuple[Path, Path]:
    presence = root / "people.csv"
    presence.write_text(
        "file,start_s,end_s,person,seat,state\ntest.mp4,0,4,A,1,present\ntest.mp4,4,6,A,,absent\n",
        encoding="utf-8",
    )
    phones = root / "phone_episodes.csv"
    phones.write_text(
        "file,start_s,end_s,person,interaction\ntest.mp4,1,3,A,texting\ntest.mp4,3,4,A,calling\n",
        encoding="utf-8",
    )
    return presence, phones


def test_clip_scores_use_events_and_merge_adjacent_phone_segments(tmp_path: Path) -> None:
    presence, phones = labels(tmp_path)
    replay = fixture_replay()
    people = read_truth(presence)["test.mp4"]
    phone = read_truth(phones, phone=True)["test.mp4"]
    score = score_clip(replay, people, phone, [(0, 1)], 1)
    assert score.mapping == {"A": 1}
    assert score.primary_switches == 0
    assert score.presence["A"].correct == score.presence["A"].total == 6
    assert score.episode_matches == score.episode_truth == score.episode_predictions == 1
    assert score.focused_starts == []
    assert score.interaction[PhoneInteraction.TEXTING].correct == 2
    assert score.interaction[PhoneInteraction.CALLING].correct == 1
    replay.episodes.append(replay.episodes[0].model_copy(update={"started_at": ts_to_dt(100.5)}))
    duplicate = score_clip(replay, people, phone, [(0, 1)], 1)
    assert duplicate.episode_matches == 1
    assert duplicate.episode_predictions == 2
    assert duplicate.focused_starts == [0.5]


def test_clip_replay_refuses_incompatible_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    labels(tmp_path)
    (tmp_path / "labels.csv").write_text(
        "file,start_s,end_s,label\ntest.mp4,0,1,focused_work\n", encoding="utf-8"
    )
    video = tmp_path / "test.mp4"
    video.write_bytes(b"private video fixture")
    cache = tmp_path / "cache"
    out = tmp_path / "tracking.md"
    settings = Settings(target_fps=1, models_dir=tmp_path)

    def fake_infer(video, settings, embedder, fingerprint):
        return fixture_replay().model_copy(update={"fingerprint": fingerprint})

    monkeypatch.setattr(evaluate, "infer", fake_infer)
    monkeypatch.setattr(evaluate, "get_settings", lambda: settings)
    monkeypatch.setattr(
        sys, "argv", ["evaluate_tracking", "--clips", str(tmp_path), "--cache", str(cache), "--out", str(out)]
    )
    evaluate.main()
    report = out.read_text(encoding="utf-8")
    assert "Episodes matched 1/1" in report
    assert "0.00s · #1 · appeared, present" in report
    assert "Â·" not in report
    replay_json = json.loads((cache / "test-hsv.json").read_text(encoding="utf-8"))
    assert set(replay_json) == {"fingerprint", "frames", "people", "episodes"}
    assert set(replay_json["frames"][0]["people"][0]) == {"person_id", "seat", "primary", "phone"}
    assert evaluate.cached_replay(cache, video, settings, HistogramEmbedder(), "hsv").frames
    settings.target_fps = 2
    with pytest.raises(ValueError, match="stale tracking replay"):
        evaluate.cached_replay(cache, video, settings, HistogramEmbedder(), "hsv")
    original = perception_fingerprint(settings)
    model = tmp_path / "face_landmarker.task"
    model.write_bytes(b"model")
    with_model = perception_fingerprint(settings)
    assert with_model != original
    # A copied model (new timestamp, same bytes) keeps caches valid; new bytes invalidate them.
    os.utime(model, ns=(1_000_000_000, 1_000_000_000))
    assert perception_fingerprint(settings) == with_model
    model.write_bytes(b"other")
    os.utime(model, ns=(2_000_000_000, 2_000_000_000))
    assert perception_fingerprint(settings) != with_model


def test_oep_subject_split_and_pair_gap(tmp_path: Path) -> None:
    for name in (
        "subject2",
        "subject4",
        "subject7",
        "subject10",
        "subject11",
        "subject13",
        "subjectmalformed",
    ):
        (tmp_path / name).mkdir()
    tune = evaluate.oep_subjects(tmp_path, "tune")
    test = evaluate.oep_subjects(tmp_path, "test")
    assert [path.name for path in tune] == ["subject2", "subject4", "subject7"]
    assert [path.name for path in test] == ["subject10", "subject11", "subject13"]
    a = np.array([1, 0], dtype=np.float32)
    b = np.array([0, 1], dtype=np.float32)
    positive, negative = evaluate.pair_scores([[(0, a), (59, b), (61, a)], [(0, b), (60, b)]])
    assert positive == [1.0, 1.0]
    assert negative == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]


def test_oep_report_excludes_proctor_intervals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for i in range(1, 5):
        path = tmp_path / f"subject{i}"
        path.mkdir()
        (path / f"{i}1.avi").touch()
    proctors = tmp_path / "proctors.csv"
    proctors.write_text("subject,start_s,end_s\nsubject3,10,20\nsubject4,,\n", encoding="utf-8")
    embedder = HistogramEmbedder()

    def fake_infer(video, settings, embedder, fingerprint, capture, *, record):
        assert not record
        for time in (0, 15, 30, 61, 120):
            frame = make_frame(timestamp=float(time), width=8, height=8)
            person_id = 2 if time == 15 else 1
            fused = make_fused(timestamp=frame.timestamp)
            fused.people = [TrackedPerson(person_id, BBox(0, 0, 1, 1), PresenceState.PRESENT)]
            capture(frame, fused)

    monkeypatch.setattr(evaluate, "infer", fake_infer)
    report = evaluate.oep_report(tmp_path, "test", Settings(), embedder, "hsv", proctors)
    assert "2 subjects" in report
    assert "| 0.92 | 100.00% | 100.00% |" in report
    assert "walks 0.571/min (2)" in report
    with pytest.raises(ValueError, match="Missing proctor labels"):
        evaluate.oep_report(tmp_path, "tune", Settings(), embedder, "hsv", proctors)
