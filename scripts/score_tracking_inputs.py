"""Replay the captured B3 inputs without loading detector backbones."""

from collections import deque
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from backend.activity.clips import clip_labels
from backend.activity.hybrid import build_classifier
from backend.anomaly.profiles import load_builtin_profiles
from backend.anomaly.scorer import build_scorer
from backend.config import Settings
from backend.core.events import PersonEvent, PhoneEpisodeEvent
from backend.core.types import ActivityLabel, ActivityPrediction, FusedFeatures, ObjectClass, SeverityLevel
from backend.objects.detector import EvidenceHold
from backend.objects.region import RegionObjects
from backend.perception.perceptor import DefaultPerceptor
from backend.tracking.replay_inputs import InputCache, TrackerInputs
from backend.tracking.scoring import Replay, ReplayFrame, ReplayPerson, read_truth, score_clip


class LegacyEvidence:
    """Reconstruct the baseline's class hold from captured raw and regional evidence."""

    def __init__(self, confidence: float) -> None:
        self.confidence = confidence
        self.hold = EvidenceHold()
        self.previous: dict[ObjectClass, tuple[float, float, int]] = {}
        self.last = float("-inf")

    def objects(self, row: TrackerInputs) -> RegionObjects:
        current = row.legacy_region.copy()
        held = current.copy()
        for item in row.objects.detections:
            if item.confidence >= self.confidence:
                current[item.label] = max(current.get(item.label, 0.0), item.confidence)
        for kind in self.hold.classes:
            prior = self.previous.get(kind)
            if kind in current:
                streak = prior[2] + 1 if prior and prior[0] == self.last else 1
                self.previous[kind] = (row.frame.timestamp, current[kind], streak)
            elif prior and not any(label != kind and label in current for label in self.hold.classes):
                at, score, streak = prior
                if streak >= self.hold.confirm_frames and row.frame.timestamp - at <= self.hold.seconds:
                    held[kind] = score
        self.last = row.frame.timestamp
        return RegionObjects(
            row.frame.sequence, row.objects.detections, row.objects.persons, row.objects.person_count, held
        )


def dropouts(rows: list[tuple[float, bool]], intervals: list[tuple[float, float]]) -> list[float]:
    """Time between positive samples with at least one missing sample inside a labeled span."""
    gaps = []
    for start, end in intervals:
        previous = None
        missing = False
        for at, hit in rows:
            if not start <= at < end:
                continue
            if hit:
                if missing and previous is not None:
                    gaps.append(round(at - previous, 3))
                previous, missing = at, False
            elif previous is not None:
                missing = True
    return gaps


def replay(
    cache: InputCache, settings: Settings, videos: Path, options: dict[str, object]
) -> dict[str, object]:
    labels = clip_labels(videos / "labels.csv")
    people = read_truth(videos / "people.csv")
    phone = read_truth(videos / "phone_episodes.csv", phone=True)
    profile = load_builtin_profiles(settings.rules_dir)["exam_strict"]
    result = {}
    for name, rows in cache.clips.items():
        if options.get("clip") not in (None, name):
            continue
        seen: list[PersonEvent] = []
        episodes: list[PhoneEpisodeEvent] = []
        frames: list[ReplayFrame] = []
        predictions: deque[FusedFeatures] = deque()
        prediction: ActivityPrediction | None = None
        activity_right = activity_total = 0
        phone_hits = phone_total = pose_hits = pose_total = 0
        focused_high = []
        availability: list[tuple[float, bool]] = []
        raw_availability: list[tuple[float, bool]] = []
        classifier = build_classifier(settings)
        predictions = deque(maxlen=classifier.window_size)
        scorer = build_scorer(profile, settings)
        detector = LegacyEvidence(settings.object_confidence)
        perceptor = DefaultPerceptor(settings)
        perceptor.bind_tracking(uuid4())
        origin = rows[0].frame.timestamp
        try:
            for row in rows:
                at = row.frame.timestamp - origin
                truth = {label for a, b, label in labels[name] if a <= at < b}
                fused = perceptor.process_detections(
                    row.frame, row.poses, row.faces, detector.objects(row), appearance=row.appearance
                )
                availability.append((at, fused.signals.phone_visible))
                raw = ObjectClass.PHONE in row.legacy_region or any(
                    detection.label == ObjectClass.PHONE
                    and detection.confidence >= settings.object_confidence
                    for detection in row.objects.detections
                )
                raw_availability.append((at, raw))
                if ActivityLabel.PHONE_USE in truth:
                    phone_hits += fused.signals.phone_visible
                    phone_total += 1
                if ActivityLabel.TALKING in truth:
                    pose_hits += fused.signals.pose_present
                    pose_total += 1
                frames.append(
                    ReplayFrame(
                        timestamp=fused.timestamp,
                        people=[
                            ReplayPerson(
                                person_id=p.person_id, seat=p.seat, primary=p.is_primary, phone=p.phone
                            )
                            for p in fused.people
                        ],
                    )
                )
                for event in perceptor.take_tracking_events():
                    if isinstance(event, PersonEvent):
                        seen.append(event)
                    else:
                        episodes.append(event)
                predictions.append(fused)
                if (fused.sequence + 1) % classifier.stride == 0:
                    prediction = classifier.predict(list(predictions))
                    if truth:
                        activity_total += 1
                        activity_right += prediction.label in truth
                anomaly = scorer.update(fused, prediction)
                if (
                    anomaly.is_event
                    and anomaly.level == SeverityLevel.HIGH
                    and ActivityLabel.FOCUSED_WORK in truth
                ):
                    focused_high.append([round(at, 3), anomaly.flags])
            episodes.extend(
                event for event in perceptor.finish_tracking() if isinstance(event, PhoneEpisodeEvent)
            )
        finally:
            perceptor.close()

        focused = [(a, b) for a, b, label in labels[name] if label == ActivityLabel.FOCUSED_WORK]
        metrics = score_clip(
            Replay(fingerprint=cache.fingerprint, frames=frames, people=seen, episodes=episodes),
            people[name],
            phone.get(name, []),
            focused,
            1 / settings.target_fps,
        )
        spans = [(row.start, row.end) for row in phone.get(name, [])]
        result[name] = {
            **asdict(metrics),
            "ids": len({event.person_id for event in seen}),
            "events": [
                [
                    round(event.timestamp.timestamp() - origin, 3),
                    event.person_id,
                    event.event,
                    event.state,
                    event.seat,
                ]
                for event in seen
            ],
            "activity": [activity_right, activity_total],
            "phone_recall": [phone_hits, phone_total],
            "pose_recall": [pose_hits, pose_total],
            "focused_high": focused_high,
            "raw_dropouts_s": dropouts(raw_availability, spans),
            "held_dropouts_s": dropouts(availability, spans),
        }
    return {"fingerprint": cache.fingerprint, "clips": result}
