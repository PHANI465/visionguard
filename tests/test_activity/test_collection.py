import argparse
import sys
from pathlib import Path
from types import ModuleType

import cv2
import pytest

from backend.activity.recordings import LABELS, recordings
from backend.config import get_settings
from backend.core.testing import make_frame, make_fused
from backend.core.types import ActivityLabel, Frame, FusedFeatures
from backend.tracking.cache import perception_fingerprint
from scripts.collect_training_data import collect, read_intervals


@pytest.mark.parametrize("offline", [True, False])
def test_recorded_vectors_and_signals_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline: bool
) -> None:
    class Source:
        exhausted = False
        closed = False
        opened = False
        sequence = 0

        def open(self) -> None:
            self.opened = True

        def close(self) -> None:
            self.closed = True

        def read(self) -> Frame | None:
            assert self.opened
            if self.sequence == 4:
                self.exhausted = True
                return None
            frame = make_frame(self.sequence, 1000 + self.sequence, width=64, height=32)
            self.sequence += 1
            return frame

    class Perceptor:
        closed = False

        def process(self, frame: Frame) -> FusedFeatures:
            return make_fused(frame.sequence, frame.timestamp, head_pitch_deg=-17)

        def close(self) -> None:
            self.closed = True

    source, perceptor = Source(), Perceptor()
    for name, factory_name, factory in [
        ("backend.capture.sources", "open_source", lambda *_: source),
        ("backend.perception.perceptor", "build_perceptor", lambda *_: perceptor),
        ("backend.perception.draw", "draw_overlay", lambda image, *_: image),
    ]:
        module = ModuleType(name)
        setattr(module, factory_name, factory)
        monkeypatch.setitem(sys.modules, name, module)
    keys = iter("2  q")
    monkeypatch.setattr(cv2, "waitKey", lambda _: ord(next(keys)))
    monkeypatch.setattr(cv2, "imshow", lambda *_: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    intervals = tmp_path / "labels.csv"
    intervals.write_text("start_s,end_s,label\n1,2,reading\n2,3,writing\n", encoding="utf-8")
    saved = collect(
        argparse.Namespace(
            out=tmp_path,
            subject="participant",
            source="0",
            from_video="clip.mp4" if offline else None,
            labels=intervals if offline else None,
        )
    )
    settings = get_settings()
    (record,) = recordings(tmp_path, expected_fingerprint=perception_fingerprint(settings))
    different = settings.model_copy(update={"people_tracking_enabled": not settings.people_tracking_enabled})
    with pytest.raises(ValueError, match="stale perception cache"):
        recordings(tmp_path, expected_fingerprint=perception_fingerprint(different))
    assert record.path == saved
    assert source.closed
    assert perceptor.closed
    assert all(s.head_pitch_deg == -17 for s in record.signals())
    expected = (
        [-1, LABELS.index(ActivityLabel.READING), LABELS.index(ActivityLabel.WRITING), -1]
        if offline
        else [1, 1]
    )
    assert record.labels.tolist() == expected
    assert record.timestamps.tolist() == ([1000, 1001, 1002, 1003] if offline else [1000, 1002])


def test_allow_overlapping_intervals(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    path.write_text("start_s,end_s,label\n0,5,talking\n2,4,reading\n", encoding="utf-8")
    assert read_intervals(path) == [(0, 5, "talking"), (2, 4, "reading")]
