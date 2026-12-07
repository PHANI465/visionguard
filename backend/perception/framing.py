"""Camera framing gate (W4 decision): check the framing at the start, and pause if the camera moves.

One framing range: the face centre inside ``face_x`` x ``face_y``, the face height inside
``face_height``, and both shoulders in view. The camera is set up into that range before
monitoring starts, and leaving it later asks for a readjust.

Setup (``checking``). Monitoring waits until every required check holds for ``hold_s``. It does
not start on its own unless ``start_timeout_s`` is set. The hands are advisory: many laptop
cameras cannot show them, so a missing hand gives advice but does not block.

Readjust. While monitoring, a subject in view but outside the range for ``readjust_after_s``
(leaning out, too close) is asked to readjust (``framing_off``, a rule logs it). Monitoring
continues, so leaning away cannot switch it off. It clears after ``hold_s`` back in range. A
face that is not seen at all is absence or looking away, which other signals cover.

Camera move. Once framing passes, a small grey thumbnail of the background (people masked out)
is the reference. A global shift (phase correlation) or a background that no longer matches
(normalized cross-correlation, so lighting changes do not count) in 3 of 4 checks means the
camera moved: monitoring pauses, ``camera_moved`` is set (a rule logs it) and the guidance runs.
It resumes when the view matches the reference again, or when the new view has been framed well
for ``rebase_s`` (then that view becomes the reference). After ``pause_timeout_s`` it resumes
regardless, so moving the camera cannot switch monitoring off.

Guidance describes the picture as the subject sees it in the (unmirrored) preview. Durations use
frame timestamps.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import cv2
import numpy as np

from backend.core.events import FramingCheckStatus, FramingStatus
from backend.core.types import BBox, Frame, FusedFeatures, ImageArray
from backend.core.types import PoseLandmark as L

GrayArray = np.ndarray[tuple[int, int], np.dtype[np.float32]]


@dataclass(frozen=True)
class FramingThresholds:
    face_x: tuple[float, float] = (0.25, 0.75)  # face centre, share of the frame width
    face_y: tuple[float, float] = (0.12, 0.70)  # face centre, share of the frame height
    face_height: tuple[float, float] = (0.12, 0.60)  # face box height, share of the frame height
    visibility: float = 0.5
    frame_edge: float = 0.98  # a landmark beyond this is out of the picture
    hold_s: float = 2.0  # good framing held this long passes the check
    hands_window_s: float = 10.0  # a hand seen within this long counts as "hands in view"
    start_timeout_s: float | None = None  # None: setup waits for good framing
    readjust_after_s: float = 3.0  # out of range this long while monitoring: ask to readjust
    # Camera move detection on a thumbnail this wide.
    thumb_width: int = 160
    moved_shift: float = 0.04  # global shift, share of the thumbnail width
    min_response: float = 0.1  # phase-correlation peak needed to trust a shift
    # Background NCC below this is a different view. People reaching or holding things up dip
    # static clips to 0.30-0.65 for a moment (idle.mp4, book.mp4), so the shift does most work.
    moved_similarity: float = 0.3
    restored_shift: float = 0.015
    restored_similarity: float = 0.75
    # Moved: off in this many of the last checks (2 s at check_every_s). A real 5% move reads
    # 0.05 shift most checks but not all (book.mp4); a person's blip is a single check.
    confirm_checks: tuple[int, int] = (3, 4)
    rebase_s: float = 5.0
    pause_timeout_s: float = 120.0
    check_every_s: float = 0.5  # background comparison rate


class FramingPhase(StrEnum):
    CHECKING = "checking"  # setup, not monitoring yet
    OK = "ok"
    READJUST = "readjust"  # out of range for a while: asked to readjust, still monitoring
    MOVED = "moved"  # paused: the camera moved


class FramingCheck(StrEnum):
    FACE = "face"
    POSITION = "position"
    DISTANCE = "distance"
    SHOULDERS = "shoulders"
    HANDS = "hands"  # advisory


REQUIRED_CHECKS = (FramingCheck.FACE, FramingCheck.POSITION, FramingCheck.DISTANCE, FramingCheck.SHOULDERS)


@dataclass(frozen=True)
class FramingState:
    phase: FramingPhase
    guidance: tuple[str, ...] = ()
    failed: frozenset[FramingCheck] = frozenset()
    hold_progress: float = 0.0  # setup: share of hold_s held so far, in steps of 0.1

    @property
    def monitoring(self) -> bool:
        return self.phase in (FramingPhase.OK, FramingPhase.READJUST)

    @property
    def message(self) -> str | None:
        return " ".join(self.guidance) or None


@dataclass(frozen=True)
class Framing:
    """One frame's framing problems, most important first, and the checks that failed."""

    blocking: tuple[str, ...] = ()
    advisory: tuple[str, ...] = ()
    failed: frozenset[FramingCheck] = frozenset()

    @property
    def face_seen(self) -> bool:
        return FramingCheck.FACE not in self.failed

    @property
    def guidance(self) -> tuple[str, ...]:
        """Step by step: the most important blocking problem, else the advice."""
        return self.blocking[:1] or self.advisory


def assess(fused: FusedFeatures, hands_seen: bool, t: FramingThresholds = FramingThresholds()) -> Framing:
    face = fused.gaze.face_bbox
    pose = fused.pose.persons[0] if fused.pose.primary_features is not None else None
    shoulders = pose is not None and all(
        pose.keypoints[i, 3] >= t.visibility and pose.keypoints[i, 1] < t.frame_edge
        for i in (L.LEFT_SHOULDER, L.RIGHT_SHOULDER)
    )
    failed: set[FramingCheck] = set() if shoulders else {FramingCheck.SHOULDERS}
    if not hands_seen:
        failed.add(FramingCheck.HANDS)
    if face is None:
        failed |= {FramingCheck.FACE, FramingCheck.POSITION, FramingCheck.DISTANCE}
        return Framing(("We can't see your face. Sit facing the camera.",), (), frozenset(failed))
    problems: list[str] = []
    cx, cy = face.center
    if face.height < t.face_height[0]:
        problems.append("Move closer to the camera.")
    elif face.height > t.face_height[1]:
        problems.append("Move back from the camera a little.")
    if problems:
        failed.add(FramingCheck.DISTANCE)
    placed = len(problems)
    if cx < t.face_x[0]:
        problems.append("You're near the left edge of the picture: turn the camera a little to your right.")
    elif cx > t.face_x[1]:
        problems.append("You're near the right edge of the picture: turn the camera a little to your left.")
    if cy < t.face_y[0]:
        problems.append("Your head is near the top of the picture: tilt the camera up a little.")
    elif cy > t.face_y[1]:
        problems.append("Your face is low in the picture: tilt the camera down a little.")
    if len(problems) > placed:
        failed.add(FramingCheck.POSITION)
    if not shoulders:
        problems.append("Both shoulders should show: move the camera back or tilt it down a little.")
    advisory: list[str] = []
    if not hands_seen:
        # With the face high in the picture there is room to tilt down; otherwise widen the view.
        how = "tilt the camera down" if cy < sum(t.face_y) / 2 else "move the camera back"
        advisory.append(f"For the best results, {how} so your hands and desk show.")
    return Framing(tuple(problems), tuple(advisory), frozenset(failed))


def _thumbnail(image: ImageArray, width: int) -> GrayArray:
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return np.asarray(gray, dtype=np.float32)


def _mask(shape: tuple[int, ...], boxes: Sequence[BBox]) -> np.ndarray[tuple[int, int], np.dtype[np.bool_]]:
    """True on the background: everything outside the people's boxes."""
    height, width = shape[:2]
    keep = np.ones((height, width), dtype=np.bool_)
    for box in boxes:
        x1, x2 = int(max(0.0, box.x1) * width), int(np.ceil(min(1.0, box.x2) * width))
        y1, y2 = int(max(0.0, box.y1) * height), int(np.ceil(min(1.0, box.y2) * height))
        keep[y1:y2, x1:x2] = False
    return keep


def compare(
    reference: GrayArray,
    current: GrayArray,
    background: np.ndarray[tuple[int, int], np.dtype[np.bool_]],
    min_response: float = FramingThresholds.min_response,
) -> tuple[float, float]:
    """(shift, similarity): the global shift as a share of the width (0 if the correlation peak
    is too weak to trust) and the background's normalized cross-correlation."""
    if background.sum() < background.size * 0.1:
        return 0.0, 1.0  # people fill the picture: nothing to compare
    a, b = reference.copy(), current.copy()
    a[~background], b[~background] = a[background].mean(), b[background].mean()
    window = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    shift = float(np.hypot(dx, dy)) / a.shape[1] if response >= min_response else 0.0
    ra, rb = reference[background], current[background]
    ra, rb = ra - ra.mean(), rb - rb.mean()
    denominator = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    similarity = float((ra * rb).sum()) / denominator if denominator > 0 else 1.0
    return shift, similarity


def _people(fused: FusedFeatures) -> list[BBox]:
    boxes = [person.bbox for person in fused.people]
    boxes += [item.bbox for item in fused.objects.persons]
    return boxes


@dataclass
class _Reference:
    thumb: GrayArray
    boxes: list[BBox] = field(default_factory=list)


class FramingGate:
    """Per-session framing state. Not thread-safe: call from the pipeline thread."""

    def __init__(self, thresholds: FramingThresholds = FramingThresholds()) -> None:
        self.thresholds = thresholds
        self._phase = FramingPhase.CHECKING
        self._started: float | None = None
        self._good_since: float | None = None
        self._hand_ts: float | None = None
        self._reference: _Reference | None = None
        self._last_check: float | None = None
        self._offs: deque[bool] = deque(maxlen=thresholds.confirm_checks[1])
        self._paused_at: float | None = None
        self._off_since: float | None = None

    @property
    def phase(self) -> FramingPhase:
        return self._phase

    def update(self, frame: Frame, fused: FusedFeatures) -> FramingState:
        t, ts = self.thresholds, fused.timestamp
        if self._started is None:
            self._started = ts
        if fused.signals.hands_visible or (fused.pose.primary_features is not None and self._wrists(fused)):
            self._hand_ts = ts
        hands_seen = self._hand_ts is not None and ts - self._hand_ts <= t.hands_window_s
        framing = assess(fused, hands_seen, t)
        good = not framing.blocking
        self._good_since = (self._good_since if self._good_since is not None else ts) if good else None
        good_for = ts - self._good_since if self._good_since is not None else -1.0
        guidance = framing.guidance
        if self._phase == FramingPhase.CHECKING:
            timed_out = t.start_timeout_s is not None and ts - self._started >= t.start_timeout_s
            if good_for >= t.hold_s or timed_out:
                self._begin(frame, fused, FramingPhase.OK)
                return FramingState(self._phase, guidance, framing.failed)
            progress = math.floor(max(0.0, good_for) / t.hold_s * 10) / 10
            return FramingState(self._phase, guidance, framing.failed, progress)
        if self._phase in (FramingPhase.OK, FramingPhase.READJUST):
            if not self._moved(frame, fused):
                return self._drift(ts, framing, good_for)
            self._phase, self._paused_at = FramingPhase.MOVED, ts
        paused_at = self._paused_at if self._paused_at is not None else ts
        # A new view becomes the reference only after being framed well for rebase_s of the pause.
        framed_for = ts - max(self._good_since, paused_at) if self._good_since is not None else -1.0
        restored = self._restored(frame, fused)
        if restored or framed_for >= t.rebase_s or ts - paused_at >= t.pause_timeout_s:
            self._begin(frame, fused, FramingPhase.OK, keep_reference=restored)
            return FramingState(self._phase, guidance, framing.failed)
        moved = ("The camera moved, so monitoring is paused. Put it back where it was.",)
        return FramingState(self._phase, moved + framing.blocking[:1], framing.failed)

    def _drift(self, ts: float, framing: Framing, good_for: float) -> FramingState:
        """Monitoring: ask for a readjust after readjust_after_s out of range with the face in
        view; clear it after hold_s back in range."""
        t = self.thresholds
        off = framing.face_seen and bool(framing.blocking)
        self._off_since = (self._off_since if self._off_since is not None else ts) if off else None
        if (
            self._phase == FramingPhase.OK
            and self._off_since is not None
            and ts - self._off_since >= t.readjust_after_s
        ):
            self._phase = FramingPhase.READJUST
        elif self._phase == FramingPhase.READJUST and good_for >= t.hold_s:
            self._phase = FramingPhase.OK
        if self._phase == FramingPhase.READJUST:
            ask = ("You're out of the camera range: please readjust.",)
            return FramingState(self._phase, ask + framing.blocking[:1], framing.failed)
        return FramingState(self._phase, framing.advisory, framing.failed)

    def _wrists(self, fused: FusedFeatures) -> bool:
        t, pose = self.thresholds, fused.pose.persons[0]
        return any(
            pose.keypoints[i, 3] >= t.visibility and pose.keypoints[i, 1] < t.frame_edge
            for i in (L.LEFT_WRIST, L.RIGHT_WRIST)
        )

    def _begin(
        self, frame: Frame, fused: FusedFeatures, phase: FramingPhase, keep_reference: bool = False
    ) -> None:
        self._phase = phase
        self._paused_at = None
        self._off_since = None
        self._offs.clear()
        self._last_check = fused.timestamp
        if not keep_reference or self._reference is None:
            self._reference = _Reference(_thumbnail(frame.image, self.thresholds.thumb_width), _people(fused))

    def _difference(self, frame: Frame, fused: FusedFeatures) -> tuple[float, float] | None:
        reference = self._reference
        if reference is None:
            return None
        current = _thumbnail(frame.image, self.thresholds.thumb_width)
        if current.shape != reference.thumb.shape:
            return 1.0, 0.0  # the resolution changed: a different camera or setting
        background = _mask(current.shape, [*reference.boxes, *_people(fused)])
        return compare(reference.thumb, current, background, self.thresholds.min_response)

    def _moved(self, frame: Frame, fused: FusedFeatures) -> bool:
        t, ts = self.thresholds, fused.timestamp
        if self._last_check is not None and ts - self._last_check < t.check_every_s:
            return False
        self._last_check = ts
        difference = self._difference(frame, fused)
        if difference is None:
            return False
        shift, similarity = difference
        self._offs.append(shift >= t.moved_shift or similarity < t.moved_similarity)
        return sum(self._offs) >= t.confirm_checks[0]

    def _restored(self, frame: Frame, fused: FusedFeatures) -> bool:
        t, ts = self.thresholds, fused.timestamp
        if self._last_check is not None and ts - self._last_check < t.check_every_s:
            return False
        self._last_check = ts
        difference = self._difference(frame, fused)
        if difference is None:
            return False
        shift, similarity = difference
        return shift <= t.restored_shift and similarity >= t.restored_similarity


def framing_status(state: FramingState, t: FramingThresholds = FramingThresholds()) -> FramingStatus:
    """The gate's state for the camera setup screen (StatusEvent.framing)."""
    checks = [
        FramingCheckStatus(id=check.value, ok=check not in state.failed, required=check in REQUIRED_CHECKS)
        for check in FramingCheck
    ]
    return FramingStatus(
        phase=state.phase.value,
        checks=checks,
        hold_progress=state.hold_progress,
        zone=(t.face_x[0], t.face_y[0], t.face_x[1], t.face_y[1]),
        face_height=t.face_height,
    )
