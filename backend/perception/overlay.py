from uuid import UUID

from backend.core.events import OverlayEvent, OverlayFace, OverlayObject, OverlayPerson, ts_to_dt
from backend.core.types import BBox, FusedFeatures, SeverityLevel


def coordinates(box: BBox) -> tuple[float, float, float, float]:
    return box.x1, box.y1, box.x2, box.y2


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
        persons=[
            OverlayPerson(
                track_id=p.track_id,
                keypoints=[(float(x), float(y), float(v)) for x, y, _, v in p.keypoints],
                bbox=coordinates(p.bbox) if p.bbox else None,
            )
            for p in fused.pose.persons
        ],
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
    )
