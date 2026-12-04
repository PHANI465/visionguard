from pathlib import Path

import pytest

from backend.config import ROOT_DIR, Settings
from backend.objects.detector import RECOMMENDED_MODEL
from scripts.finetune_detector import dataset, finetune, image_files


def test_missing_and_evaluation_only_data(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No external detector dataset"):
        dataset(tmp_path / "unavailable.yaml", tmp_path / "work")
    with pytest.raises(ValueError, match="Evaluation-only"):
        image_files(tmp_path, str(ROOT_DIR / "data/sample_videos"))
    with pytest.raises(ValueError, match="Evaluation-only"):
        image_files(tmp_path, str(tmp_path / "oep/subject1"))


@pytest.mark.models
def test_one_epoch_cpu_export_and_comparison(tmp_path: Path) -> None:
    s = Settings()
    report = finetune(Path("coco8.yaml"), tmp_path, s.models_dir / f"{RECOMMENDED_MODEL}.pt", 1, 160)
    content = report.read_text(encoding="utf-8")
    assert "4 held-out images" in content
    assert "| Base |" in content
    assert "| Fine-tuned OpenVINO |" in content
    assert list(tmp_path.rglob("*_openvino_model/*.xml"))
