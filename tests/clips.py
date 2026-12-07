"""The recorded sample clips (``data/sample_videos/*.mp4``) are webcam recordings of real people,
so they are kept out of git. Tests that replay them skip when a clip is absent, as in CI."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.config import ROOT_DIR

CLIPS = ROOT_DIR / "data" / "sample_videos"


def require_clip(name: str) -> Path:
    """The clip's path, or skip the test: record it as data/sample_videos/README.md describes."""
    path = CLIPS / name
    if not path.is_file():
        pytest.skip(f"{name} is not in git; record it as data/sample_videos/README.md describes")
    return path
