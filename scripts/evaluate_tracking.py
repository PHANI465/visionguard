"""Score identity, presence and phone episodes on clips, or body re-ID on OEP."""

import argparse
import csv
import hashlib
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from itertools import combinations, pairwise, product
from pathlib import Path
from uuid import uuid4

import numpy as np

from backend.activity.clips import clip_labels
from backend.capture.sources import FileSource
from backend.config import Settings, get_settings
from backend.core.events import PersonEvent, PhoneEpisodeEvent
from backend.core.types import ActivityLabel, FloatArray, Frame, FusedFeatures
from backend.perception.perceptor import DefaultPerceptor
from backend.tracking.appearance import AppearanceEmbedder, HistogramEmbedder, OnnxEmbedder, body_crop
from backend.tracking.cache import perception_fingerprint
from backend.tracking.people import TrackingThresholds
from backend.tracking.scoring import Replay, ReplayFrame, ReplayPerson, read_truth, score_clip

Sample = Callable[[Frame, FusedFeatures], None]
Interval = tuple[float, float]
OEP_MIN_PAIR_SECONDS = 60.0


def make_embedder(
    name: str, settings: Settings, osnet_weights: Path | None
) -> tuple[AppearanceEmbedder, str]:
    if name == "hsv":
        return HistogramEmbedder(), name
    path = settings.models_dir / "clip" / "vision_model_quantized.onnx" if name == "clip" else osnet_weights
    if path is None or not path.is_file():
        raise ValueError(f"Provide local {name} ONNX weights; ImageNet-only provenance is required for OSNet")
    stat = path.stat()
    return OnnxEmbedder(path, clip=name == "clip"), f"{name}:{path.name}:{stat.st_size}:{stat.st_mtime_ns}"


def tracking_fingerprint(settings: Settings, embedder: str, video: Path) -> str:
    stat = video.stat()
    source = f"{perception_fingerprint(settings)}:{embedder}:{video.name}:{stat.st_size}:{stat.st_mtime_ns}"
    return hashlib.sha256(source.encode()).hexdigest()


def infer(
    video: Path,
    settings: Settings,
    embedder: AppearanceEmbedder,
    fingerprint: str,
    capture: Sample | None = None,
    *,
    record: bool = True,
) -> Replay:
    frames: list[ReplayFrame] = []
    people: list[PersonEvent] = []
    episodes: list[PhoneEpisodeEvent] = []
    with ExitStack() as stack:
        source = FileSource(str(video), settings.target_fps, settings)
        stack.callback(source.close)
        source.open()
        perceptor = DefaultPerceptor(settings, appearance=embedder)
        perceptor.bind_tracking(uuid4())
        stack.callback(perceptor.close)

        def collect(events: Sequence[PersonEvent | PhoneEpisodeEvent]) -> None:
            if record:
                for event in events:
                    if isinstance(event, PersonEvent):
                        people.append(event)
                    else:
                        episodes.append(event)

        count = 0
        while (frame := source.read()) is not None:
            fused = perceptor.process(frame)
            if capture is not None:
                capture(frame, fused)
            if record:
                frames.append(
                    ReplayFrame(
                        timestamp=frame.timestamp,
                        people=[
                            ReplayPerson(
                                person_id=p.person_id, seat=p.seat, primary=p.is_primary, phone=p.phone
                            )
                            for p in fused.people
                        ],
                    )
                )
            collect(perceptor.take_tracking_events())
            count += 1
        collect(perceptor.finish_tracking())
        if not count or any(perceptor.failures.values()):
            raise RuntimeError(f"{video.name}: {count} frames; perception failures {perceptor.failures}")
    return Replay(fingerprint=fingerprint, frames=frames, people=people, episodes=episodes)


def cached_replay(
    directory: Path,
    video: Path,
    settings: Settings,
    embedder: AppearanceEmbedder,
    tag: str,
) -> Replay:
    path = directory / f"{video.stem}-{tag.split(':', 1)[0]}.json"
    fingerprint = tracking_fingerprint(settings, tag, video)
    if path.is_file():
        replay = Replay.model_validate_json(path.read_bytes())
        if replay.fingerprint != fingerprint:
            raise ValueError(
                f"{path}: stale tracking replay; choose a new --cache directory or remove this file"
            )
        return replay
    replay = infer(video, settings, embedder, fingerprint)
    directory.mkdir(parents=True, exist_ok=True)
    staging = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        staging.write_text(replay.model_dump_json(), encoding="utf-8")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return replay


def clip_report(root: Path, cache: Path, settings: Settings, embedder: AppearanceEmbedder, tag: str) -> str:
    people = read_truth(root / "people.csv")
    phone = read_truth(root / "phone_episodes.csv", phone=True)
    activities = clip_labels(root / "labels.csv")
    period = 1 / settings.target_fps
    lines = ["# B3 clip acceptance", "", f"Embedder {tag.split(':', 1)[0]}, {settings.target_fps:g} FPS.", ""]
    for name in sorted(people.keys() | phone.keys() | activities.keys()):
        video = root / name
        if not video.is_file() or name not in people:
            lines.append(f"- {name} pending video or people labels.")
            continue
        replay = cached_replay(cache, video, settings, embedder, tag)
        focused = [(a, b) for a, b, label in activities.get(name, []) if label == ActivityLabel.FOCUSED_WORK]
        labels = [*people[name], *phone.get(name, [])]
        offset = replay.frames[0].timestamp
        if round(replay.frames[-1].timestamp - offset + period, 1) < round(max(row.end for row in labels), 1):
            raise ValueError(f"{name}: tracking replay ends before the ground truth")
        score = score_clip(replay, people[name], phone.get(name, []), focused, period)
        lines += [
            f"## {name}",
            "",
            f"- Ground truth to session IDs {score.mapping}. Primary switches {score.primary_switches}.",
            f"- {len({event.person_id for event in replay.people})} distinct session IDs.",
            "- Presence " + ", ".join(f"{person} {rate}" for person, rate in score.presence.items()) + ".",
            f"- Episodes matched {score.episode_matches}/{score.episode_truth}; "
            f"{score.episode_predictions} predicted. Focused-work starts {score.focused_starts}.",
        ]
        lines.extend(f"- {label.value} {rate}." for label, rate in score.interaction.items())
        for event in replay.people:
            start = event.timestamp.timestamp() - offset
            extra = f" ({event.absent_s:.2f} s gone)" if event.absent_s is not None else ""
            lines.append(f"- {start:.2f}s Â· #{event.person_id} Â· {event.event}, {event.state.value}{extra}")
        lines.append("")
    return "\n".join(lines)


def oep_subjects(root: Path, split: str) -> list[Path]:
    subjects = sorted(
        (path for path in root.glob("subject*") if path.is_dir() and path.name[7:].isdigit()),
        key=lambda path: int(path.name[7:]),
    )
    if len(subjects) < 4:
        raise ValueError(f"Expected at least two OEP subjects per split in {root}")
    midpoint = len(subjects) // 2
    return subjects[:midpoint] if split == "tune" else subjects[midpoint:]


def pair_scores(samples: list[list[tuple[float, FloatArray]]]) -> tuple[list[float], list[float]]:
    positive = [
        float(np.dot(a, b))
        for items in samples
        for (start, a), (end, b) in combinations(items, 2)
        if end - start >= OEP_MIN_PAIR_SECONDS
    ]
    negative = [
        float(np.dot(a, b))
        for first, second in combinations(samples, 2)
        for (_, a), (_, b) in product(first, second)
    ]
    return positive, negative


def oep_walk_ins(path: Path | None) -> dict[str, list[Interval]]:
    if path is None:
        return {}
    intervals: dict[str, list[Interval]] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sink = intervals.setdefault(row["subject"], [])
            if row["start_s"] or row["end_s"]:
                start, end = float(row["start_s"]), float(row["end_s"])
                if not 0 <= start < end:
                    raise ValueError(f"{path}: invalid proctor interval {row}")
                sink.append((start, end))
    return intervals


class OepSamples:
    def __init__(self, embedder: AppearanceEmbedder, walk_ins: list[Interval]) -> None:
        self.embedder = embedder
        self.walk_ins = walk_ins
        self.origin: float | None = None
        self.sampled: list[tuple[float, FloatArray]] = []
        self.ids: list[int] = []
        self.seconds = 0.0
        self._previous: float | None = None

    def collect(self, frame: Frame, fused: FusedFeatures) -> None:
        if self.origin is None:
            self.origin = frame.timestamp
        time = frame.timestamp - self.origin
        if any(start <= time < end for start, end in self.walk_ins):
            self._previous = None
            return
        if self._previous is not None:
            self.seconds += time - self._previous
        self._previous = time
        if fused.signals.person_count != 1 or len(fused.people) != 1:
            return
        person = fused.people[0]
        if not self.ids or person.person_id != self.ids[-1]:
            self.ids.append(person.person_id)
        if not self.sampled or time - self.sampled[-1][0] >= OEP_MIN_PAIR_SECONDS:
            crop = body_crop(frame, person.bbox)
            if crop.size:
                self.sampled.append((time, self.embedder.embed(crop)))


def oep_report(
    root: Path,
    split: str,
    settings: Settings,
    embedder: AppearanceEmbedder,
    tag: str,
    proctors: Path | None,
) -> str:
    subjects = oep_subjects(root, split)
    exclusions = oep_walk_ins(proctors)
    if proctors is not None and (missing := {path.name for path in subjects} - exclusions.keys()):
        raise ValueError(f"Missing proctor labels for {', '.join(sorted(missing))}")
    samples = []
    switches, minutes = 0, 0.0
    for subject in subjects:
        (video,) = subject.glob("*1.avi")
        observed = OepSamples(embedder, exclusions.get(subject.name, []))
        infer(video, settings, embedder, "", observed.collect, record=False)
        samples.append(observed.sampled)
        switches += sum(a != b for a, b in pairwise(observed.ids))
        minutes += observed.seconds / 60
        print(f"Scored {subject.name}", flush=True)
    positive, negative = pair_scores(samples)
    if not positive or not negative:
        raise ValueError("Insufficient OEP crop pairs")
    shipped = TrackingThresholds().reid_similarity
    thresholds = sorted({0.80, 0.85, 0.90, shipped, 0.95, 0.97, 0.99}) if split == "tune" else [shipped]
    rows = [
        f"# B3 OEP {split} split",
        "",
        f"{len(subjects)} subjects at {settings.target_fps:g} FPS, embedder {tag.split(':', 1)[0]}.",
        f"{len(positive)} same-subject pairs at least 60 s apart; {len(negative)} different-subject pairs.",
        "Different rooms make negatives easier than a shared room. Pair scores are appearance-only; "
        "live relinking also applies a position prior.",
        "",
        "| Cosine threshold | True-match rate | False-match rate |",
        "|---:|---:|---:|",
    ]
    for threshold in thresholds:
        tp, fp = (sum(score >= threshold for score in scores) for scores in (positive, negative))
        rows.append(f"| {threshold:.2f} | {tp / len(positive):.2%} | {fp / len(negative):.2%} |")
    if proctors is not None and minutes:
        rows += [
            "",
            f"ID switches excluding labelled proctor walks {switches / minutes:.3f}/min ({switches}).",
        ]
    else:
        rows += [
            "",
            "Proctor-excluded ID switch rate unavailable. Supply --oep-proctors with walk-in intervals.",
        ]
    return "\n".join(rows) + "\n"


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, default=settings.data_dir / "sample_videos")
    parser.add_argument("--cache", type=Path, default=settings.data_dir / "training" / "tracking")
    parser.add_argument("--oep", action="store_true")
    parser.add_argument(
        "--oep-root", type=Path, default=settings.data_dir / "external" / "oep" / "OEP database"
    )
    parser.add_argument(
        "--oep-proctors", type=Path, help="CSV with subject,start_s,end_s; use empty times for no walk-in"
    )
    parser.add_argument("--split", choices=("tune", "test"))
    parser.add_argument("--embedder", choices=("hsv", "clip", "osnet"), default="hsv")
    parser.add_argument("--osnet-weights", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.oep != (args.split is not None):
        parser.error("--oep and an explicit --split tune|test must be used together")
    if not settings.people_tracking_enabled:
        parser.error("Enable people_tracking_enabled to score B3")
    embedder, tag = make_embedder(args.embedder, settings, args.osnet_weights)
    if args.oep:
        result = oep_report(args.oep_root, args.split, settings, embedder, tag, args.oep_proctors)
    else:
        result = clip_report(args.clips, args.cache, settings, embedder, tag)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
