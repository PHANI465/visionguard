from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
import pytest
from ultralytics.utils import ASSETS

from backend.capture.sources import open_source
from backend.config import ROOT_DIR, Settings
from backend.core.types import Frame
from backend.perception.perceptor import DefaultPerceptor

pytestmark = pytest.mark.models


def require_models(settings: Settings) -> None:
    required = ("pose_landmarker_full.task", "face_landmarker.task", "yolov8n_openvino_model")
    missing = [name for name in required if not (settings.models_dir / name).exists()]
    if missing:
        pytest.skip(f"Run scripts/download_models.py; missing {', '.join(missing)}")


def test_real_cpu_inference() -> None:
    settings = Settings(object_backend="openvino")
    require_models(settings)
    bgr = cv2.imread(str(Path(ASSETS) / "bus.jpg"))
    assert bgr is not None
    image = np.asarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
    with closing(DefaultPerceptor(settings)) as p:
        result = p.process(Frame(image, 0, "ultralytics-bus", 0))
        assert not any(p.failures.values())
        assert result.objects.person_count >= 1
        assert result.pose.persons


@pytest.mark.parametrize("name", ["focused", "phone", "look_away"])
def test_recorded_scenario(name: str) -> None:
    path = ROOT_DIR / "data" / "sample_videos" / f"{name}.mp4"
    if not path.is_file():
        pytest.skip(f"Missing human recording: {path.name}")
    settings = Settings()
    require_models(settings)
    with (
        closing(open_source("file", str(path), 5, settings)) as source,
        closing(DefaultPerceptor(settings)) as p,
    ):
        for frame in iter(source.read, None):
            signals = p.process(frame).signals
            assert not any(p.failures.values())
            if {
                "focused": signals.person_count >= 1,
                "phone": signals.phone_visible,
                "look_away": signals.face_present and signals.gaze_off_screen,
            }[name]:
                return
    pytest.fail(f"Expected {name} signal in {path.name}")
