from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from backend.config import Settings
from backend.core.testing import make_frame
from backend.core.types import BBox, ObjectClass, ObjectDetection
from backend.objects import detector
from backend.objects.classes import class_mapping
from backend.objects.detector import RECOMMENDED_MODEL, RECOMMENDED_SIZE, YoloObjectDetector, model_path
from backend.objects.region import RegionObjects


def v8n(models_dir: Path) -> Settings:
    """The yolov8n fallback export (640 px), independent of the default model."""
    return Settings(models_dir=models_dir, object_model="yolov8n", object_imgsz=640)


def test_backends(tmp_path: Path) -> None:
    s = v8n(tmp_path)
    with pytest.raises(FileNotFoundError):
        model_path(s)
    for name in ("yolov8n.pt", "yolov8n.onnx", "yolov8n_openvino_model"):
        p = tmp_path / name
        if p.suffix:
            p.touch()
        else:
            p.mkdir()
        assert model_path(s) == p
    assert model_path(s.model_copy(update={"object_backend": "torch"})).suffix == ".pt"
    assert all(class_mapping()[c.value] == c for c in ObjectClass)


@pytest.mark.parametrize("tracking", [True, False])
def test_detector(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tracking: bool) -> None:
    (tmp_path / "yolov8n.pt").touch()
    model = Mock()
    rows = MagicMock()
    rows.__len__.return_value = 3
    rows.cls = np.array([0, 1, 2])
    rows.id = np.array([4, 5, 6]) if tracking else None
    rows.conf = np.array([0.9, 0.8, 0.6])
    rows.xyxyn = np.array([[-0.1, 0, 0.6, 1.2]] * 3)
    model.track.return_value = [Mock(boxes=rows, names={0: "person", 1: "custom", 2: "unknown"})]
    monkeypatch.setattr(detector, "YOLO", lambda *a, **kw: model)
    det = YoloObjectDetector(v8n(tmp_path), {"custom": ObjectClass.PHONE})
    frame = make_frame()
    frame.image[:] = (210, 20, 0)
    result = det.detect(frame)
    assert model.track.call_args.args[0][0, 0].tolist() == [0, 20, 210]
    assert model.track.call_args.kwargs["persist"]
    assert result.person_count == len(result.persons) == 1
    (phone,) = result.detections
    assert phone.track_id == (5 if tracking else None)
    assert phone.label == ObjectClass.PHONE
    assert phone.raw_label == "custom"
    assert phone.bbox.to_list() == [0, 0, 0.6, 1]
    det.close()
    with pytest.raises(RuntimeError, match="closed"):
        det.detect(frame)


def test_default_settings_name_the_recommended_export() -> None:
    s = Settings()
    assert s.object_model == f"{RECOMMENDED_MODEL}_{RECOMMENDED_SIZE}_int8"
    assert s.object_imgsz == RECOMMENDED_SIZE


def test_phone_evidence_is_held_briefly_on_frame_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "yolov8n.pt").touch()
    model = Mock()

    def boxes(conf: float) -> list[Mock]:
        rows = MagicMock()
        rows.__len__.return_value = 1
        rows.cls, rows.id, rows.conf = np.array([0]), None, np.array([conf])
        rows.xyxyn = np.array([[0.1, 0.5, 0.3, 0.9]])
        return [Mock(boxes=rows, names={0: "cell phone"})]

    monkeypatch.setattr(detector, "YOLO", lambda *a, **kw: model)
    det = YoloObjectDetector(v8n(tmp_path), regional=False)

    def visible(ts: float, conf: float) -> dict[ObjectClass, float]:
        model.track.return_value = boxes(conf)
        frame = make_frame()
        frame.timestamp = ts
        result = det.detect(frame)
        assert isinstance(result, RegionObjects)
        return result.visible_scores

    assert visible(9.0, 0.8) == {}  # a single-frame detection ...
    assert visible(9.2, 0.1) == {}  # ... is never held
    assert visible(10.0, 0.7) == {}  # a live box is reported as a detection, not as held evidence
    assert visible(10.2, 0.8) == {}  # confirmed on two consecutive frames
    assert visible(10.8, 0.1) == {ObjectClass.PHONE: 0.8}  # missed for 0.6 s: still held
    assert visible(11.4, 0.1) == {}  # 1.2 s since last seen: released
    assert visible(11.6, 0.9) == {}
    assert visible(11.8, 0.9) == {}
    assert visible(2.0, 0.1) == {}  # timestamps went backwards: a new stream forgets the phone
    det.close()


def test_held_phone_ends_when_a_book_is_seen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "yolov8n.pt").touch()
    model = Mock()
    rows = MagicMock()
    rows.__len__.return_value = 0
    rows.cls, rows.id, rows.conf, rows.xyxyn = np.array([]), None, np.array([]), np.zeros((0, 4))
    model.track.return_value = [Mock(boxes=rows, names={})]
    monkeypatch.setattr(detector, "YOLO", lambda *a, **kw: model)
    det = YoloObjectDetector(v8n(tmp_path), regional=False)
    region = Mock()
    det._region = region
    det._pool = None
    person = ObjectDetection(ObjectClass.PERSON, "person", 0.9, BBox(0.2, 0.1, 0.8, 1.0))
    rows_with_person = MagicMock()
    rows_with_person.__len__.return_value = 1
    rows_with_person.cls, rows_with_person.id = np.array([0]), None
    rows_with_person.conf, rows_with_person.xyxyn = np.array([0.9]), np.array([person.bbox.to_list()])
    model.track.return_value = [Mock(boxes=rows_with_person, names={0: "person"})]

    def scores(ts: float, seen: dict[ObjectClass, float]) -> dict[ObjectClass, float]:
        region.score.return_value = seen
        region.thresholds.min_region_iou = 2.0  # always rescore the current frame
        frame = make_frame()
        frame.timestamp = ts
        result = det.detect(frame)
        assert isinstance(result, RegionObjects)
        return result.visible_scores

    phone, book = {ObjectClass.PHONE: 0.7}, {ObjectClass.BOOK: 0.8}
    assert scores(1.0, phone) == phone
    assert scores(1.2, phone) == phone
    assert scores(1.4, {}) == phone  # nothing seen: the confirmed phone is held
    assert scores(1.6, book) == book  # a book is seen: the phone is not carried over
    det.close()


def test_previous_primary_roi_wins_over_larger_bystander(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from backend.objects.region import RegionTarget

    (tmp_path / "yolov8n.pt").touch()
    monkeypatch.setattr(detector, "YOLO", lambda *a, **kw: Mock())
    model = YoloObjectDetector(v8n(tmp_path), regional=False)
    small = BBox(0.1, 0.1, 0.4, 0.8)
    bigger = BBox(0.5, 0.05, 0.99, 1)
    others = [
        ObjectDetection(ObjectClass.PERSON, "person", 0.9, bigger, 8),
        ObjectDetection(ObjectClass.PERSON, "person", 0.8, small, 7),
    ]
    monkeypatch.setattr(model, "_boxes", lambda _: ([], others))
    recognizer = Mock()
    recognizer.thresholds.min_region_iou = 0.7
    recognizer.score.return_value = {ObjectClass.PHONE: 0.8}
    model._region = recognizer
    model._pool = ThreadPoolExecutor(1)
    prior = RegionTarget(BBox(0.11, 0.1, 0.41, 0.8), 7, 1)
    source = make_frame()
    try:
        result = model.detect_owned(source, prior)
        assert result.region_target == RegionTarget(small, 7, 1)
        assert result.visible_scores == {ObjectClass.PHONE: 0.8}
        recognizer.score.assert_called_once_with(source, prior.bbox, owner=prior.owner)
    finally:
        model.close()
