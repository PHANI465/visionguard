from math import radians, sin

import cv2
import numpy as np

from backend.core.types import POSE_CONNECTIONS, BBox, FusedFeatures, ImageArray
from backend.gaze.estimator import GazeThresholds
from backend.pose.features import THRESHOLDS


def draw_overlay(image_rgb: ImageArray, fused: FusedFeatures, severity: float) -> ImageArray:
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]

    def pixel(x: float, y: float) -> tuple[int, int]:
        return round(x * (w - 1)), round(y * (h - 1))

    def box(bounds: BBox, color: tuple[int, int, int]) -> None:
        cv2.rectangle(canvas, pixel(bounds.x1, bounds.y1), pixel(bounds.x2, bounds.y2), color, 2)

    for person in fused.pose.persons:
        for a, b in POSE_CONNECTIONS:
            start, end = person.keypoints[[a, b]]
            if min(start[3], end[3]) >= THRESHOLDS.visibility:
                cv2.line(canvas, pixel(*start[:2]), pixel(*end[:2]), (80, 220, 160), 2)
    gaze = fused.gaze
    if gaze.face_bbox:
        bounds = gaze.face_bbox
        box(bounds, (100, 190, 255))
        x, y = bounds.center
        dx, dy = gaze.iris_offset or (0.0, 0.0)
        gain = GazeThresholds().iris_degrees
        end = pixel(
            x + bounds.width * sin(radians((gaze.yaw_deg or 0) + gain * dx)),
            y - bounds.height * sin(radians((gaze.pitch_deg or 0) + gain * dy)),
        )
        cv2.arrowedLine(canvas, pixel(x, y), end, (255, 200, 40), 2)
    for obj in (*fused.objects.persons, *fused.objects.detections):
        box(obj.bbox, (255, 165, 70))
        cv2.putText(
            canvas,
            f"{obj.label.value} {obj.confidence:.0%}",
            pixel(obj.bbox.x1, obj.bbox.y1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 165, 70),
            1,
            cv2.LINE_AA,
        )
    score = float(np.clip(severity, 0, 1))
    cv2.rectangle(canvas, (0, h - 5), (w - 1, h - 1), (45, 45, 45), -1)
    if score:
        cv2.rectangle(
            canvas,
            (0, h - 5),
            (round(score * (w - 1)), h - 1),
            (round(255 * score), round(255 * (1 - score)), 50),
            -1,
        )
    return canvas
