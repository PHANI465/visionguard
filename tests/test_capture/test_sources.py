import sys
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event
from unittest.mock import Mock
from uuid import uuid4

import cv2
import numpy as np
import pytest

from backend.capture import sources
from backend.capture.buffer import CircularBuffer
from backend.capture.sources import (
    BrowserSource,
    CaptureLimits,
    FileSource,
    RtspSource,
    WebcamSource,
    open_source,
)
from backend.config import Settings
from backend.core.protocols import FrameSource, SourceError
from backend.core.types import ImageArray


def test_buffer() -> None:
    with pytest.raises(ValueError, match="positive"):
        CircularBuffer[int](0)
    buf = CircularBuffer[int](3)
    for i in range(4):
        buf.append(i)
    snap = buf.snapshot()
    assert snap == [1, 2, 3]
    assert len(buf) == 3
    buf.clear()
    assert len(buf) == 0
    assert snap == [1, 2, 3]


def test_file(tmp_path: Path) -> None:
    upload = str(uuid4())
    path = tmp_path / (upload + ".mp4")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 30, (160, 100))
    assert writer.isOpened()
    for i in range(90):
        image = np.zeros((100, 160, 3), np.uint8)
        cv2.rectangle(image, (i, 30), (i + 30, 60), (0, 0, 255), -1)
        writer.write(image)
    writer.release()
    before = time.time()
    with closing(open_source("file", upload, 5, Settings(upload_dir=tmp_path, frame_max_side=80))) as src:
        assert isinstance(src, FrameSource)
        assert not src.is_live
        src.open()
        frames = list(iter(src.read, None))
        assert len(frames) == 15
        assert src.exhausted
        for i, frame in enumerate(frames):
            assert frame.sequence == i
            assert frame.timestamp - frames[0].timestamp == pytest.approx(i / 5, abs=1e-5)
            assert frame.image.shape == (50, 80, 3)
            assert frame.image.flags.c_contiguous
            assert frame.image[22, i * 3 + 7, 0] > 200
        assert before <= frames[0].timestamp <= time.time()
    with pytest.raises(SourceError, match="closed"):
        src.read()


def test_invalid_sources(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        BrowserSource("b", 0, Settings())
    with pytest.raises(SourceError, match="exist"):
        FileSource("missing", 5, Settings(upload_dir=tmp_path)).open()
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"x")
    with pytest.raises(SourceError, match="valid frame rate"):
        FileSource(str(bad), 5, Settings()).open()
    with pytest.raises(SourceError, match="integer"):
        WebcamSource("bad", 5, Settings()).open()


def test_browser() -> None:
    src = BrowserSource("client", 100, Settings(frame_max_side=12))
    src.open()
    assert src.read(0.001) is None
    t = time.time()
    for i in range(2):
        image = np.full((20, 30, 3), (0, i * 150, 230), np.uint8)
        ok, encoded = cv2.imencode(".jpg", image)
        assert ok
        assert src.push_jpeg(encoded.tobytes(), t + i)
    assert not src.push_jpeg(encoded.tobytes(), t)
    assert not src.push_jpeg(b"", t)
    assert not src.push_jpeg(b"bad", t)
    assert src.frames_dropped == 1
    frame = src.read(0)
    assert frame
    assert frame.timestamp == t + 1
    assert frame.image.shape == (8, 12, 3)
    assert frame.image[0, 0] == pytest.approx([230, 150, 0], abs=2)
    assert src.last_frame_age_s >= 0
    assert src.push_jpeg(encoded.tobytes(), t + 2)
    assert src.read(0.1) is not None
    with ThreadPoolExecutor(1) as pool:
        read = pool.submit(src.read, 5)
        src.close()
        assert read.result(timeout=1) is None
    assert not src.push_jpeg(encoded.tobytes(), t + 3)


def fake_capture(opened: bool, reads: Sequence[bool] = ()) -> Mock:
    cap = Mock()
    cap.isOpened.return_value = opened
    outcomes = iter(reads)
    cap.read.side_effect = lambda: (next(outcomes, False), np.zeros((12, 12, 3), np.uint8))
    return cap


def test_rtsp_reconnect(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sources, "LIMITS", CaptureLimits(0.002, 0.004))
    caps = [fake_capture(True, [True]), fake_capture(False), fake_capture(True, [True])]
    first_consumed, second_consumed = Event(), Event()

    def reads(consumed: Event) -> Iterator[tuple[bool, ImageArray]]:
        yield True, np.zeros((12, 12, 3), np.uint8)
        assert consumed.wait(timeout=5)
        yield False, np.zeros((12, 12, 3), np.uint8)

    caps[0].read.side_effect = reads(first_consumed)
    caps[2].read.side_effect = reads(second_consumed)
    factory = Mock(side_effect=[*caps, fake_capture(False), fake_capture(False)])
    monkeypatch.setattr(cv2, "VideoCapture", factory)
    src = RtspSource("rtsp://example.test/camera", 1000, Settings(source_reconnect_max_attempts=2))
    with closing(src):
        src.open()
        src.open()
        assert src.read() is not None
        first_consumed.set()
        assert src.read() is not None
        second_consumed.set()
        with pytest.raises(SourceError, match="exhausted"):
            src.read()
    assert factory.call_count == 5
    assert factory.call_args.args[1] == cv2.CAP_FFMPEG
    assert all(c.release.called for c in caps)


def test_webcam_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    cap = fake_capture(True)
    stop = Event()
    cap.read.side_effect = lambda: (stop.wait(0.002) is False, np.zeros((16, 20, 3), np.uint8))
    factory = Mock(side_effect=[fake_capture(False), cap])
    monkeypatch.setattr(cv2, "VideoCapture", factory)
    with closing(open_source("webcam", "0", 5, Settings())) as source:
        assert source.read()
        stop.set()
    assert [c.args[1] for c in factory.call_args_list] == [cv2.CAP_DSHOW, cv2.CAP_MSMF]
    cap.set.assert_any_call(cv2.CAP_PROP_BUFFERSIZE, 1)
    assert cap.release.called


@pytest.mark.camera
def test_webcam_live() -> None:
    with closing(open_source("webcam", "0", 5, Settings())) as src:
        start = time.monotonic()
        seq = []
        while time.monotonic() - start < 5:
            frame = src.read()
            if frame is not None:
                seq.append(frame.sequence)
        assert len(seq) >= 2
        assert seq == sorted(set(seq))


def test_network_backoff_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    cap = fake_capture(False)
    factory = Mock(return_value=cap)
    monkeypatch.setattr(cv2, "VideoCapture", factory)
    source = RtspSource("http://example.test/video", 5, Settings(source_reconnect_max_attempts=6))
    waits: list[float] = []
    stopped = Event()
    signal = Mock(wraps=stopped)

    def record_delay(delay: float) -> bool:
        waits.append(delay)
        return stopped.is_set()

    signal.wait.side_effect = record_delay
    monkeypatch.setattr(sources, "Event", lambda: signal)
    factory.side_effect = [fake_capture(True), *([cap] * 6)]
    with closing(source):
        source.open()
        with pytest.raises(SourceError, match="exhausted"):
            source.read()
    assert waits == [0.5, 1, 2, 4, 8, 8]


def test_file_presentation_times_and_codec_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "variable.mp4"
    path.touch()
    cap = fake_capture(True, [True] * 4)
    cap.get.side_effect = [30.0, 0.0, 75.0, 200.0, 0.0]
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: cap)
    with closing(open_source("file", str(path), 30, Settings())) as source:
        frames = list(iter(source.read, None))
    start = frames[0].timestamp
    assert [f.timestamp - start for f in frames] == pytest.approx([0, 0.075, 0.2, 0.2 + 1 / 30], abs=1e-6)
