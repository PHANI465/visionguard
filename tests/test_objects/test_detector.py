from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from backend.config import Settings
from backend.core.testing import make_frame
from backend.core.types import ObjectClass
from backend.objects import detector
from backend.objects.classes import class_mapping
from backend.objects.detector import YoloObjectDetector, model_path


def test_backends(tmp_path: Path) -> None:
    s = Settings(models_dir=tmp_path)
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
    det = YoloObjectDetector(Settings(models_dir=tmp_path), {"custom": ObjectClass.PHONE})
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
