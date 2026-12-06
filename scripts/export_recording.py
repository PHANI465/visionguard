"""Export a recorded, reviewed session as an evaluation clip (W4 P2c).

Copies ``data/recordings/<session>.mp4`` to ``<out>/<name>.mp4`` and writes the human verdicts in
the ``data/sample_videos`` CSV formats, on video time:

* ``labels.csv`` (file,start_s,end_s,label): activity lines marked correct keep the prediction;
  lines marked wrong with a correction take the correction. Wrong without a correction, and
  unmarked lines, are not labelled (the evaluator scores labelled seconds only).
* ``phone_episodes.csv`` (file,start_s,end_s,person,interaction): phone episodes marked correct.
  Person 1 is ``A``, 2 is ``B``, and so on.
* ``anomalies.csv`` (file,at_s,flags,verdict): every marked alert, right or wrong. The wrong ones
  are the false positives to study and to mine as training negatives.

Re-exporting a session replaces its rows. The default out dir is git-ignored: recordings are
personal data.

    uv run python scripts/export_recording.py <session-id> [--name my_phone_test] [--out data/recorded_clips]
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import shutil
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import structlog
from sqlalchemy import select

from backend.config import Settings, get_settings
from backend.core.types import ActivityLabel
from backend.db.engine import make_engine, make_sessionmaker
from backend.db.models import LabelFeedbackRow, PhoneEpisodeRow, Session
from backend.pipeline.recording import RecordingInfo, load_recording, recording_paths

log = structlog.get_logger()

LABEL_HEADER = ("file", "start_s", "end_s", "label")
PHONE_HEADER = ("file", "start_s", "end_s", "person", "interaction")
ANOMALY_HEADER = ("file", "at_s", "flags", "verdict")
_ACTIVITY_LABELS = {label.value for label in ActivityLabel}


@dataclass(frozen=True)
class Verdict:
    """The fields of a label_feedback row the export needs."""

    item_key: str
    kind: str
    predicted: str
    verdict: str
    corrected_label: str | None
    start_at: datetime
    end_at: datetime | None


def _t(info: RecordingInfo, at: datetime) -> float:
    return round(info.video_time(at.timestamp()), 2)


def activity_rows(info: RecordingInfo, verdicts: Iterable[Verdict]) -> list[tuple[float, float, str]]:
    rows = []
    for v in verdicts:
        if v.kind != "activity" or v.end_at is None:
            continue
        label = v.predicted if v.verdict == "correct" else v.corrected_label
        if label not in _ACTIVITY_LABELS:
            continue
        start, end = _t(info, v.start_at), _t(info, v.end_at)
        if end > start:
            rows.append((start, end, label))
    return sorted(rows)


def phone_rows(
    info: RecordingInfo, verdicts: Iterable[Verdict], persons: dict[str, int]
) -> list[tuple[float, float, str, str]]:
    rows = []
    for v in verdicts:
        if v.kind != "phone_episode" or v.verdict != "correct" or v.end_at is None:
            continue
        person = persons.get(v.item_key.removeprefix("phone:"))
        if person is None:
            continue
        rows.append((_t(info, v.start_at), _t(info, v.end_at), chr(ord("A") + person - 1), v.predicted))
    return sorted(rows)


def anomaly_rows(info: RecordingInfo, verdicts: Iterable[Verdict]) -> list[tuple[float, str, str]]:
    rows = [
        (_t(info, v.start_at), v.predicted.replace(",", ";"), v.verdict)
        for v in verdicts
        if v.kind == "anomaly"
    ]
    return sorted(rows)


def merge_csv(path: Path, header: Sequence[str], file: str, rows: Iterable[Sequence[object]]) -> int:
    """Replace ``file``'s rows in ``path`` (created with ``header`` if missing). Returns rows written."""
    kept: list[list[str]] = []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            existing = next(reader, None)
            if existing is not None and tuple(existing) != tuple(header):
                raise ValueError(f"{path} has header {existing}, expected {list(header)}")
            kept = [row for row in reader if row and row[0] != file]
    new = [[file, *map(str, row)] for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(kept + new)
    return len(new)


async def _load(settings: Settings, session_id: uuid.UUID) -> tuple[list[Verdict], dict[str, int]]:
    engine = make_engine(settings.database_url)
    try:
        async with make_sessionmaker(engine)() as db:
            if await db.get(Session, session_id) is None:
                raise SystemExit(f"No session {session_id}")
            rows = (
                await db.execute(select(LabelFeedbackRow).where(LabelFeedbackRow.session_id == session_id))
            ).scalars()
            verdicts = [
                Verdict(r.item_key, r.kind, r.predicted, r.verdict, r.corrected_label, r.start_at, r.end_at)
                for r in rows
            ]
            episodes = (
                await db.execute(select(PhoneEpisodeRow).where(PhoneEpisodeRow.session_id == session_id))
            ).scalars()
            return verdicts, {str(e.id): e.person_id for e in episodes}
    finally:
        await engine.dispose()


def export(settings: Settings, session_id: uuid.UUID, name: str, out: Path) -> dict[str, int]:
    info = load_recording(settings.recording_dir, session_id)
    if info is None:
        raise SystemExit(f"Session {session_id} has no finished recording in {settings.recording_dir}")
    verdicts, persons = asyncio.run(_load(settings, session_id))
    file = f"{name}.mp4"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(recording_paths(settings.recording_dir, session_id)[0], out / file)
    counts = {
        "labels": merge_csv(out / "labels.csv", LABEL_HEADER, file, activity_rows(info, verdicts)),
        "phone_episodes": merge_csv(
            out / "phone_episodes.csv", PHONE_HEADER, file, phone_rows(info, verdicts, persons)
        ),
        "anomalies": merge_csv(out / "anomalies.csv", ANOMALY_HEADER, file, anomaly_rows(info, verdicts)),
    }
    log.info("recording_exported", session_id=str(session_id), clip=str(out / file), **counts)
    return counts


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("session_id", type=uuid.UUID)
    parser.add_argument("--name", help="clip name without .mp4 (default rec_<first 8 of the id>)")
    parser.add_argument("--out", type=Path, default=settings.data_dir / "recorded_clips")
    args = parser.parse_args()
    counts = export(settings, args.session_id, args.name or f"rec_{str(args.session_id)[:8]}", args.out)
    print(f"Exported to {args.out}: {counts}")


if __name__ == "__main__":
    main()
