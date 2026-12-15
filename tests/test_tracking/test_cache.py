from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from backend.config import Settings
from backend.tracking import cache


def test_a_library_upgrade_invalidates_cached_perception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(models_dir=tmp_path)
    installed = {name: "1.0" for name in cache._LIBRARIES}
    monkeypatch.setattr(cache, "version", lambda name: installed[name])
    before = cache.perception_fingerprint(settings)
    assert cache.perception_fingerprint(settings) == before  # stable while nothing changes

    installed["mediapipe"] = "1.1"  # no repo file, setting or model file changed
    assert cache.perception_fingerprint(settings) != before


def test_a_missing_library_is_recorded_not_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def version(name: str) -> str:
        if name == "torch":
            raise PackageNotFoundError(name)
        return "1.0"

    monkeypatch.setattr(cache, "version", version)
    assert cache._library_versions()["torch"] == "absent"
    with_torch = dict.fromkeys(cache._LIBRARIES, "1.0")
    monkeypatch.setattr(cache, "version", lambda name: with_torch[name])
    present = cache.perception_fingerprint(Settings(models_dir=tmp_path))
    monkeypatch.setattr(cache, "version", version)
    assert cache.perception_fingerprint(Settings(models_dir=tmp_path)) != present
