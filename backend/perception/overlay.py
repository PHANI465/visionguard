from uuid import UUID

from backend.core.events import (
    OverlayAudio,
    OverlayEvent,
    OverlayFace,
    OverlayHand,
    OverlayObject,
    OverlayPerson,
    ts_to_dt,
)
from backend.core.types import BBox, FusedFeatures, PersonPose, Posture, SeverityLevel, TrackedPerson


def _audio(fused: FusedFeatures) -> OverlayAudio | None:
    s = fused.signals
    return OverlayAudio(level_db=s.sound_db, label=s.sound_label, speech=s.speech) if s.audio_active else None


def coordinates(box: BBox) -> tuple[float, float, float, float]:
    return box.x1, box.y1, box.x2, box.y2


def _keypoints(pose: PersonPose) -> list[tuple[float, float, float]]:
    return [(float(x), float(y), float(v)) for x, y, _, v in pose.keypoints]


def _posture(fused: FusedFeatures, person: TrackedPerson) -> Posture | None:
    if person.standing:
        return Posture.STANDING
    return Posture(fused.signals.posture) if person.is_primary else None


def _people(fused: FusedFeatures) -> list[OverlayPerson]:
    if fused.people:
        return [
            OverlayPerson(
                track_id=person.track_id,
                bbox=coordinates(person.bbox),
                person_id=person.person_id,
                seat=person.seat,
                state=person.state,
                phone=person.phone,
                posture=_posture(fused, person),
                keypoints=_keypoints(fused.pose.persons[person.pose_index])
                if person.pose_index is not None
                else [],
            )
            for person in fused.people
        ]
    return [
        OverlayPerson(
            track_id=pose.track_id,
            keypoints=_keypoints(pose),
            bbox=coordinates(pose.bbox) if pose.bbox else None,
        )
        for pose in fused.pose.persons
    ]


def to_overlay_event(
    session_id: UUID | str, fused: FusedFeatures, severity: float, level: SeverityLevel
) -> OverlayEvent:
    gaze = fused.gaze
    return OverlayEvent(
        session_id=UUID(str(session_id)),
        timestamp=ts_to_dt(fused.timestamp),
        sequence=fused.sequence,
        width=fused.frame_size[0],
        height=fused.frame_size[1],
        severity=severity,
        level=level,
        persons=_people(fused),
        face=OverlayFace(
            bbox=coordinates(gaze.face_bbox) if gaze.face_bbox else None,
            yaw=gaze.yaw_deg,
            pitch=gaze.pitch_deg,
            roll=gaze.roll_deg,
            gaze_region=gaze.gaze_region,
            off_screen=gaze.off_screen,
            eyes_closed=gaze.eyes_closed,
        )
        if gaze.face_detected
        else None,
        objects=[
            OverlayObject(
                label=o.label.value, confidence=o.confidence, bbox=coordinates(o.bbox), track_id=o.track_id
            )
            for o in (*fused.objects.persons, *fused.objects.detections)
        ],
        hands=[
            OverlayHand(
                landmarks=[(float(x), float(y)) for x, y, _ in hand.landmarks],
                side=hand.side,
                gesture=hand.gesture.value,
                primary=hand.primary,
            )
            for hand in fused.hands
        ],
        audio=_audio(fused),
    )
