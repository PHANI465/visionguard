from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pytest

from backend.core.types import Frame
from backend.pipeline.recording import (
    RecordingGap,
    RecordingInfo,
    RecordingOptions,
    SessionRecorder,
    load_recording,
    recording_paths,
    remove_recording,
)

T0 = 1_765_000_000.0


def frame(ts: float, value: int, size: tuple[int, int] = (64, 48)) -> Frame:
    width, height = size
    return Frame(np.full((height, width, 3), value, np.uint8), ts, "test", 0)


def read_back(path: Path) -> list[int]:
    """Mean grey value of each decoded frame."""
    capture = cv2.VideoCapture(str(path))
    values = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        values.append(round(float(image.mean())))
    capture.release()
    return values


def test_uneven_frames_become_a_constant_rate_video_on_frame_time(tmp_path: Path) -> None:
    sid = uuid4()
    recorder = SessionRecorder(tmp_path, sid, fps=5)
    # 0.0 s, then a 0.6 s stall, then two frames faster than 5 fps (the second is dropped).
    for ts, value in ((0.0, 0), (0.2, 50), (0.8, 100), (0.85, 150), (1.0, 200)):
        recorder.write(frame(T0 + ts, value))
    info = recorder.close()

    assert info is not None
    assert info.codec in ("avc1", "mp4v")
    assert (info.width, info.height, info.fps, info.started_ts) == (64, 48, 5, T0)
    assert info.frames == 6  # slots 0.0 .. 1.0 s
    assert info.duration_s == pytest.approx(1.2)
    values = read_back(recording_paths(tmp_path, sid)[0])
    assert len(values) == 6
    # The 0.2 s frame stays on screen through the stall (slots 0.4 and 0.6); 0.85 s is dropped.
    assert [round(v / 50) * 50 for v in values] == [0, 50, 50, 50, 100, 200]
    assert load_recording(tmp_path, sid) == info


def test_long_gaps_are_cut_and_listed(tmp_path: Path) -> None:
    sid = uuid4()
    recorder = SessionRecorder(tmp_path, sid, fps=5, options=RecordingOptions(max_fill_s=2.0))
    recorder.write(frame(T0, 10))
    recorder.write(frame(T0 + 1.0, 20))
    recorder.write(frame(T0 + 61.0, 30))  # 59.8 s after the last written slot
    info = recorder.close()

    assert info is not None
    assert info.gaps == [RecordingGap(1.2, pytest.approx(59.8))]
    assert info.frames == 7
    assert info.video_time(T0 + 1.0) == pytest.approx(1.0)
    assert info.video_time(T0 + 30.0) == pytest.approx(1.2)  # inside the cut: shown at the cut
    assert info.video_time(T0 + 61.0) == pytest.approx(1.2)
    assert info.video_time(T0 + 62.0) == pytest.approx(2.2)
    assert load_recording(tmp_path, sid) == info


def test_a_resolution_change_is_scaled_to_the_first_size(tmp_path: Path) -> None:
    sid = uuid4()
    recorder = SessionRecorder(tmp_path, sid, fps=5)
    recorder.write(frame(T0, 60))
    recorder.write(frame(T0 + 0.2, 120, size=(128, 96)))
    info = recorder.close()
    assert info is not None
    assert info.frames == 2
    assert len(read_back(recording_paths(tmp_path, sid)[0])) == 2


def test_no_frames_means_no_recording_and_remove_is_idempotent(tmp_path: Path) -> None:
    sid = uuid4()
    assert SessionRecorder(tmp_path, sid, fps=5).close() is None
    assert load_recording(tmp_path, sid) is None
    recorder = SessionRecorder(tmp_path, sid, fps=5)
    recorder.write(frame(T0, 0))
    recorder.close()
    remove_recording(tmp_path, sid)
    remove_recording(tmp_path, sid)
    assert not any(path.exists() for path in recording_paths(tmp_path, sid))


def test_video_time_never_goes_negative() -> None:
    info = RecordingInfo(started_ts=T0, fps=5, frames=10, width=64, height=48, codec="avc1")
    assert info.video_time(T0 - 3) == 0.0
    assert info.video_time(T0 + 1.5) == pytest.approx(1.5)
