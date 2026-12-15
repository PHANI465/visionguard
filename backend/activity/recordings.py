"""Recording validation, deterministic grouped splits and CI fixtures."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from backend.core.features import FEATURE_DIM, FEATURE_SCHEMA_VERSION
from backend.core.testing import make_fused
from backend.core.types import ActivityLabel, FloatArray, Signals

LABELS = tuple(ActivityLabel)


@dataclass
class Recording:
    path: Path
    vectors: FloatArray
    labels: NDArray[np.int64]  # -1 marks an unlabeled frame
    timestamps: NDArray[np.float64]
    events: NDArray[np.int64] | None

    def signals(self) -> list[Signals]:
        with self.path.with_suffix(".jsonl").open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        if [row["timestamp"] for row in rows] != self.timestamps.tolist():
            raise ValueError(f"{self.path}: signal timestamps do not match the recording")
        return [Signals(**row["signals"]) for row in rows]


def recordings(directory: Path, *, expected_fingerprint: str | None = None) -> list[Recording]:
    return [
        load_recording(path, expected_fingerprint=expected_fingerprint)
        for path in sorted(directory.glob("*.npz"))
    ]


def load_recording(path: Path, *, expected_fingerprint: str | None = None) -> Recording:
    """Load and validate one recording; refuse it if its perception fingerprint is stale."""
    with np.load(path, allow_pickle=False) as data:
        if int(data["schema_version"]) != FEATURE_SCHEMA_VERSION:
            raise ValueError(f"{path}: incompatible schema_version")
        if expected_fingerprint is not None and (
            "perception_fingerprint" not in data
            or str(data["perception_fingerprint"]) != expected_fingerprint
        ):
            raise ValueError(f"{path}: stale perception cache; rebuild with scripts/collect_training_data.py")
        vectors = data["vectors"].astype(np.float32)
        timestamps = data["timestamps"].astype(np.float64)
        labels = np.array(
            [LABELS.index(ActivityLabel(s)) if s else -1 for s in data["labels"]], dtype=np.int64
        )
        events = data["event_labels"].astype(np.int64) if "event_labels" in data else None
        if (
            vectors.shape != (len(labels), FEATURE_DIM)
            or timestamps.shape != labels.shape
            or not np.isfinite(vectors).all()
            or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) <= 0)
            or (events is not None and (events.shape != labels.shape or not np.isin(events, (0, 1)).all()))
        ):
            raise ValueError(f"{path}: invalid recording arrays")
        return Recording(path, vectors, labels, timestamps, events)


def grouped_split(
    records: list[Recording], seed: int
) -> tuple[list[Recording], list[Recording], list[Recording]]:
    """Assign whole files, distributing rare activities before common ones."""
    if len(records) < 3:
        raise ValueError(
            "At least three recordings are required for separate train, validation and test sets"
        )
    n = len(records)
    holdout = max(1, round(n * 0.1))
    sizes = np.array([n - 2 * holdout, holdout, holdout])
    counts = np.array([np.bincount(r.labels[r.labels >= 0], minlength=len(LABELS)) for r in records])
    totals = counts.sum(axis=0).clip(min=1)
    target = sizes[:, None] / n * totals
    assigned = np.zeros_like(target)
    groups: list[list[Recording]] = [[], [], []]
    rng = np.random.default_rng(seed)
    order = sorted(rng.permutation(n), key=lambda i: -float((counts[i] / totals).sum()))
    for i in order:
        choices = [g for g in range(3) if len(groups[g]) < sizes[g]]

        before = assigned - target
        costs = np.sum(((before + counts[i]) ** 2 - before**2) / target.clip(min=1), axis=1)
        group = min(choices, key=costs.__getitem__)
        assigned[group] += counts[i]
        groups[group].append(records[i])
    return groups[0], groups[1], groups[2]


def window_targets(labels: NDArray[np.int64], window: int, stride: int) -> list[tuple[int, int]]:
    """Return (start, target); a window cannot cross an unlabeled interval."""
    result = []
    for start in range(0, len(labels) - window + 1, stride):
        chunk = labels[start : start + window]
        if np.all(chunk >= 0):
            result.append((start, int(np.bincount(chunk[-10:]).argmax())))
    return result


def synthetic_recordings(directory: Path, seed: int = 7) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for file_id in range(10):
        path = directory / f"synthetic_{file_id:02}.npz"
        vectors, labels, times, events = [], [], [], []
        with path.with_suffix(".jsonl").open("w", encoding="utf-8") as handle:
            frames_per_label = 36
            for i in range(frames_per_label * len(LABELS)):
                label = LABELS[(file_id + i // frames_per_label) % len(LABELS)]
                phone = label == ActivityLabel.PHONE_USE
                absent = label == ActivityLabel.ABSENT
                people = 0 if absent else 1 + int(label == ActivityLabel.MULTIPLE_PEOPLE)
                pitch = -25.0 if label == ActivityLabel.WRITING else 0.0
                fused = make_fused(
                    i,
                    1_700_000_000 + file_id * 300 + i / 5,
                    person_count=people,
                    face_count=people,
                    face_present=not absent,
                    pose_present=not absent,
                    phone_visible=phone,
                    phone_near_hand=phone,
                    gaze_off_screen=label == ActivityLabel.LOOKING_AWAY,
                    head_yaw_deg=40.0 if label == ActivityLabel.LOOKING_AWAY else 0.0,
                    book_visible=label == ActivityLabel.READING,
                    reaching=label == ActivityLabel.REACHING,
                    head_pitch_deg=pitch,
                    eyes_closed=label == ActivityLabel.IDLE,
                    ear=0.1 if label == ActivityLabel.IDLE else 0.3,
                    mar=0.1 + 0.4 * (i % 2) if label == ActivityLabel.TALKING else 0.05,
                    slots={
                        "pose_15_y": 0.5 if pitch else 0.0,
                        "pose_15_x": (i % 12) * 0.02 if pitch else float(label == ActivityLabel.REACHING),
                    },
                    rng=rng,
                    noise=0.001,
                )
                vectors.append(fused.vector)
                labels.append(label.value)
                times.append(fused.timestamp)
                events.append(int(phone or people > 1))
                handle.write(
                    json.dumps({"timestamp": fused.timestamp, "signals": fused.signals.to_dict()}) + "\n"
                )
        np.savez_compressed(
            path,
            vectors=vectors,
            labels=labels,
            timestamps=times,
            event_labels=events,
            schema_version=FEATURE_SCHEMA_VERSION,
        )
