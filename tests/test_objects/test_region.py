from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from backend.core.testing import make_frame
from backend.core.types import BBox, ObjectClass
from backend.objects import region
from backend.objects.lenses import camera_patch


def test_camera_geometry_and_unrelated_disks() -> None:
    canvas = np.full((240, 400, 3), 170, np.uint8)
    for x, y, radius in ((110, 100, 10), (137, 126, 10)):
        cv2.circle(canvas, (x, y), radius, (25, 25, 25), -1, cv2.LINE_AA)
    assert camera_patch(canvas) is None  # two lenses alone are not a camera island
    cv2.circle(canvas, (135, 101), 5, (44, 44, 44), -1, cv2.LINE_AA)
    proposal = camera_patch(canvas)
    assert proposal is not None
    cv2.circle(canvas, (109, 126), 3, (38, 38, 38), -1, cv2.LINE_AA)
    island = camera_patch(canvas)
    assert island is not None
    assert island.size < canvas.size
    assert camera_patch(canvas[:2]) is None


def test_region_classifier_recognizes_pages_and_checks_timestamp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session = Mock()
    monkeypatch.setattr(region, "_encoder", lambda _: session)
    monkeypatch.setattr(region, "camera_patch", lambda _: None)
    np.save(tmp_path / "prompts.npy", np.eye(3, dtype=np.float32))
    np.save(tmp_path / "camera-prompts.npy", np.eye(3, dtype=np.float32))
    session.run.return_value = [np.array([[0, 1, 0]], np.float32)]
    detector = region.RegionRecognizer(tmp_path)
    frame = make_frame()
    person = BBox(0, 0, 1, 1)
    assert ObjectClass.BOOK in detector.score(frame, person)
    assert ObjectClass.BOOK in detector.score(frame, person)
    assert session.run.call_count == 1
    assert detector.score(frame, BBox(0, 0, 0, 0)) == {}
    frame.timestamp += 2
    session.run.return_value = [np.array([[0, 0, 1]], np.float32)]
    assert detector.score(frame, person) == {}
    frame.timestamp += 2
    monkeypatch.setattr(region, "camera_patch", lambda crop: crop)
    session.run.return_value = [np.array([[1, 0, 0]], np.float32)]
    assert ObjectClass.PHONE in detector.score(frame, person)


def _posteriors(first: float) -> np.ndarray[tuple[int, ...], np.dtype[np.float32]]:
    """An embedding whose softmax over three orthonormal prompts gives `first` to prompt 0.

    The recognizer normalizes the embedding, so pick the logit offset c that makes
    |log p + c| equal the CLIP temperature; the softmax is invariant to c.
    """
    rest = (1 - first) / 2
    logits = np.log([first, rest, rest])
    scale = region.RegionSettings().temperature_inverse
    a, b, c = len(logits), 2 * logits.sum(), float(logits @ logits) - scale**2
    offset = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    return np.asarray([logits + offset], np.float32)


def test_patch_proposals_need_stricter_confirmation_than_region_crops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session = Mock()
    monkeypatch.setattr(region, "_encoder", lambda _: session)
    np.save(tmp_path / "prompts.npy", np.eye(3, dtype=np.float32))
    np.save(tmp_path / "camera-prompts.npy", np.eye(3, dtype=np.float32))
    recognizer = region.RegionRecognizer(tmp_path)
    crop = make_frame().image
    session.run.return_value = [_posteriors(0.55)]
    # A majority phone posterior is enough on the region crop ...
    monkeypatch.setattr(region, "camera_patch", lambda _: None)
    assert recognizer._recognize(crop) == {ObjectClass.PHONE: pytest.approx(0.55, abs=0.01)}
    # ... but a lens proposal at 0.55 is rejected, and the region crop decides instead.
    calls: list[int] = []

    def propose(image: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]) -> object:
        calls.append(1)
        return image[:8, :8]

    monkeypatch.setattr(region, "camera_patch", propose)
    session.run.side_effect = [[_posteriors(0.55)], [_posteriors(0.2)]]
    assert recognizer._recognize(crop) == {}
    assert calls == [1]
    assert session.run.call_count == 3


def test_handheld_hold_is_scoped_to_person_after_occlusion() -> None:
    from backend.objects.region import HandheldHistory

    history = HandheldHistory()
    phone = {ObjectClass.PHONE: 0.8}
    book = {ObjectClass.BOOK: 0.9}
    history.update(0, {1: phone, 2: {}})
    history.update(0.2, {1: phone, 2: {}})
    assert history.update(0.4, {1: {}, 2: book}) == {1: phone, 2: book}
    assert history.update(0.6, {2: {}}) == {2: {}}
    assert history.update(1.4, {1: {}, 2: {}}) == {1: {}, 2: {}}
