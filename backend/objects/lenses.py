"""Find a rear camera array to localize a small or truncated handset for recognition."""

from dataclasses import dataclass
from itertools import combinations
from math import cos, hypot, pi, sin, sqrt

import cv2
import numpy as np

from backend.core.types import ImageArray


@dataclass(frozen=True)
class LensGeometry:
    min_radius: float = 1.0
    max_relative_radius: float = 0.18
    min_axis_ratio: float = 0.48
    min_fill: float = 0.55
    max_fill: float = 0.9
    duplicate_distance: float = 0.45
    max_side: int = 800
    min_pair_scale: float = 0.67
    min_spacing: float = 1.75
    max_spacing: float = 5.0
    flash_min_scale: float = 0.18
    flash_max_scale: float = 0.78
    min_height: float = 0.22
    max_height: float = 1.0
    min_contrast: float = 10.0
    max_candidates: int = 48
    patch_radii: float = 6.0
    max_symmetry_error: float = 0.38
    min_lens_radius: float = 3.0
    max_case_variation: float = 22.0
    ring_radius: float = 1.6
    ring_samples: int = 16


@dataclass(frozen=True)
class Disk:
    x: float
    y: float
    radius: float


def camera_patch(rgb: ImageArray, t: LensGeometry = LensGeometry()) -> ImageArray | None:
    """Magnified patch around a likely rear camera array, for semantic verification.

    A candidate is a pair of similarly sized dark lenses plus an off-axis flash/sensor in a
    localized cluster. A candidate whose lenses also sit in a uniform case ring is preferred.
    """
    if min(rgb.shape[:2]) < 3:
        return None
    scale = min(1.0, t.max_side / max(rgb.shape[:2]))
    gray = cv2.cvtColor(
        cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY
    )
    height, width = gray.shape
    # MSER finds a stable dark region at its own intensity; flash, microphone and
    # glass lenses need not all survive one global threshold.
    mser = cv2.MSER.create()
    mser.setMinArea(5)
    mser.setMaxArea(max(6, int(pi * (min(width, height) * t.max_relative_radius) ** 2)))
    regions, boxes = mser.detectRegions(gray)
    disks: list[Disk] = []
    for raw_pixels, (x, y, w, h) in zip(regions, boxes, strict=True):
        pixels = np.asarray(raw_pixels)
        radius = sqrt(len(pixels) / pi)
        if radius < t.min_radius or min(w, h) < t.min_axis_ratio * max(w, h):
            continue
        if not t.min_fill <= len(pixels) / (w * h) <= t.max_fill:
            continue
        surround = gray[
            max(0, y - h // 3) : min(height, y + h + h // 3), max(0, x - w // 3) : min(width, x + w + w // 3)
        ]
        if gray[pixels[:, 1], pixels[:, 0]].mean() + t.min_contrast > surround.mean():
            continue
        cx, cy = pixels.mean(axis=0)
        if not any(hypot(d.x - cx, d.y - cy) < radius * t.duplicate_distance for d in disks):
            disks.append(Disk(cx, cy, radius))
    disks.sort(key=lambda d: d.radius, reverse=True)
    proposal: ImageArray | None = None
    for a, b in combinations(disks[: t.max_candidates], 2):
        if b.radius < max(t.min_lens_radius, t.min_pair_scale * a.radius):
            continue
        dx, dy = b.x - a.x, b.y - a.y
        distance = hypot(dx, dy)
        if not t.min_spacing * a.radius <= distance <= t.max_spacing * a.radius:
            continue
        sides: list[tuple[float, float]] = []
        for flash in disks:
            if not t.flash_min_scale * a.radius <= flash.radius <= t.flash_max_scale * b.radius:
                continue
            fx, fy = flash.x - a.x, flash.y - a.y
            along = (fx * dx + fy * dy) / distance**2
            across = (fx * dy - fy * dx) / distance**2
            if 0 <= along <= 1 and t.min_height <= abs(across) <= t.max_height:
                sides.append((along, across))
        if not sides:
            continue
        cx, cy = (a.x + b.x) / 2, (a.y + b.y) / 2
        r = t.patch_radii * a.radius
        patch = rgb[
            max(0, int((cy - r) / scale)) : round(min(height, cy + r) / scale),
            max(0, int((cx - r) / scale)) : round(min(width, cx + r) / scale),
        ]
        # Two smaller apertures on opposite sides of a dual lens axis distinguish
        # a camera island from buttons. Require a common, uniform mounting surface.
        for (u, v), (other_u, z) in combinations(sides, 2):
            if v * z >= 0 or hypot(u + other_u - 1, v + z) > t.max_symmetry_error:
                continue
            rings = []
            for disk in (a, b):
                center = float(gray[round(disk.y), round(disk.x)])
                samples = []
                for i in range(t.ring_samples):
                    theta = 2 * pi * i / t.ring_samples
                    px = round(disk.x + t.ring_radius * disk.radius * cos(theta))
                    py = round(disk.y + t.ring_radius * disk.radius * sin(theta))
                    if 0 <= px < width and 0 <= py < height:
                        samples.append(float(gray[py, px]))
                if len(samples) >= t.ring_samples // 2:
                    q1, median, q3 = np.percentile(samples, [25, 50, 75])
                    if q3 - q1 <= t.max_case_variation and median - center >= t.min_contrast:
                        rings.append(float(median))
            if len(rings) == 2 and abs(rings[0] - rings[1]) <= t.max_case_variation:
                return patch
        if proposal is None:
            proposal = patch
    return proposal
