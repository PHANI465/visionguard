"""Regenerate the self-contained Kaggle notebook from the detector scripts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/finetune_detector.ipynb"
FILES = (
    "__init__.py",
    "detector_data.py",
    "prepare_detector_data.py",
    "finetune_detector.py",
    "oi_phone_holdouts.txt",
)

PREFLIGHT = """import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

import torch

if not torch.cuda.is_available():
    raise RuntimeError("Set Accelerator to GPU in Kaggle Notebook Settings and rerun.")
try:
    for endpoint in (
        "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv",
        "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000000139.jpg",
        "https://github.com/ultralytics/assets/releases/tag/v8.3.0",
        "https://pypi.org/simple/ultralytics/",
    ):
        # Endpoints are fixed HTTPS URLs for the public upstream services.
        with urlopen(endpoint, timeout=20) as response:  # noqa: S310
            response.read(1)
except OSError as exc:
    raise RuntimeError(
        "Turn on Internet in Kaggle Notebook Settings and verify the dataset hosts are reachable."
    ) from exc

os.chdir("/kaggle/working")
Path("scripts").mkdir(exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "ultralytics==8.3.217"], check=True)
"""

INSTRUCTIONS = """# VisionGuard handheld phone detector, future training recipe

The A3 experiment closed after Version 1. This notebook records the revised defaults for a future run.

1. Import this notebook into Kaggle.
2. Enable a GPU accelerator and Internet in Notebook Settings.
3. Select **Run All**. The notebook writes `/kaggle/working/visionguard-phone-v2-run.zip`.
4. Download that zip to `models/finetunes/` in the VisionGuard perception worktree.

The notebook reserves COCO retention validation from train2017 before selecting replay images. Eligible
checkpoints are ranked on expanded Open Images validation. Official and expanded test metrics are reported
separately. The embedded Open Images hold-out lists are frozen before fitting.
Estimated target is under three hours. Actual runtime depends on the GPU and download speed.
"""

PREPARE = """from scripts.detector_data import BASE_WEIGHTS
from scripts.prepare_detector_data import download

weights = download(
    f"https://github.com/ultralytics/assets/releases/download/v8.3.0/{BASE_WEIGHTS}",
    Path("weights") / BASE_WEIGHTS,
)
# Execute the embedded module using the notebook kernel's Python and fixed arguments.
subprocess.run(  # noqa: S603
    [
        sys.executable,
        "-m",
        "scripts.prepare_detector_data",
        "--root",
        "/kaggle/working",
        "--weights",
        str(weights),
        "--device",
        "0",
    ],
    check=True,
)
"""

TRAIN = """from tempfile import mkdtemp

work = mkdtemp(prefix="phone-training-", dir="/kaggle/working")
bundle = "/kaggle/working/visionguard-phone-v2-run.zip"
# Execute the embedded module with paths set by the notebook.
subprocess.run(  # noqa: S603
    [
        sys.executable,
        "-m",
        "scripts.finetune_detector",
        "--data",
        "/kaggle/working/handheld_phone/data.yaml",
        "--weights",
        str(weights),
        "--device",
        "0",
        "--work",
        work,
        "--out",
        bundle,
    ],
    check=True,
)
print(f"Download {bundle} from Kaggle's output files.")
"""


def notebook_text() -> str:
    sections = [("code", PREFLIGHT), ("markdown", INSTRUCTIONS)]
    sections.extend(
        ("code", f"%%writefile scripts/{name}\n" + (ROOT / "scripts" / name).read_text(encoding="utf-8-sig"))
        for name in FILES
    )
    sections.extend([("code", PREPARE), ("code", TRAIN)])
    cells = []
    for index, (kind, source) in enumerate(sections, 1):
        cell: dict[str, object] = {
            "cell_type": kind,
            "id": f"visionguard-{index}",
            "metadata": {},
            "source": source.rstrip().splitlines(True),
        }
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    return (
        json.dumps(
            {
                "cells": cells,
                "metadata": {
                    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                    "language_info": {"name": "python"},
                    "kaggle": {"accelerator": "gpu", "isInternetEnabled": True},
                },
                "nbformat": 4,
                "nbformat_minor": 5,
            },
            indent=1,
            ensure_ascii=False,
        )
        + "\n"
    )


def main() -> None:
    NOTEBOOK.parent.mkdir(exist_ok=True)
    NOTEBOOK.write_text(notebook_text(), encoding="utf-8")


if __name__ == "__main__":
    main()
