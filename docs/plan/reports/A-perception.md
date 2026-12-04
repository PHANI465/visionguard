# Stream A · Perception handoff

The final webcam run processed 151 frames at 960 × 540 in 30.06 seconds on the Intel i5-1240P. Total latency was **70.40 ms p50 and 121.62 ms p95**, at **5.02 FPS**. Both runs met the 150 ms p95 and 4.8 FPS acceptance limits. The three recording-dependent assertions are pending human footage.

## Delivered

| Paths | Implementation |
| --- | --- |
| `backend/capture/{sources,buffer}.py` | Webcam and FFmpeg readers keep the newest frame. Browser ingest accepts JPEGs from a second thread. File sampling preserves presentation time with a frame-index fallback. The factory opens the source and tolerates the caller opening it again. |
| `backend/pose/{backend,features}.py` | CPU MediaPipe Tasks VIDEO inference, primary pose selection, shoulder-relative geometry, visibility gates and posture. |
| `backend/gaze/{face,estimator}.py` | Full-frame face inference, primary-face association, head angles, iris position, EAR/MAR and median-calibrated gaze. Baseline time advances between consecutive face observations using the frame timestamps. |
| `backend/objects/{classes,detector}.py` | Session-local YOLO and ByteTrack, OpenVINO/ONNX/Torch selection, configurable class mapping and person counts. |
| `backend/perception/{fusion,perceptor,draw,overlay}.py` | Three concurrent inference branches, failure counters and backend recovery, all 114 feature slots, signals, RGB preview and WebSocket overlays. |
| `scripts/download_models.py`, `models/README.md` | Versioned upstream downloads, local OpenVINO and ONNX exports, runtime verification, sources and licenses. |
| `scripts/benchmark_pipeline.py`, `data/sample_videos/README.md` | Per-stage timing, resource measurements, backend comparison mode and the six requested recording scenarios. |
| `tests/test_{capture,pose,gaze,objects,perception}/` | Synthetic video and geometry, deterministic reconnect backoff, concurrency, branch failures, real inference and live camera coverage. |

## Dependencies and setup

The ML extra and generated `uv.lock` resolve MediaPipe 0.10.21, Ultralytics 8.3.217, OpenVINO 2025.3.0, Torch 2.8.0+cpu and torchvision 0.23.0+cpu on Windows. Explicit ML dependencies include ONNX, ONNX Runtime, lap and psutil. A uv override removes the duplicate OpenCV wheel. The installed environment contained only `opencv-contrib-python 4.11.0.86`. OpenCV, MediaPipe, Ultralytics and CPU Torch imported together under Python 3.11.14.

```powershell
uv venv --python 3.11
uv sync --extra ml --group dev
uv run python scripts/download_models.py
uv run pytest -rs --cov=backend.capture --cov=backend.pose --cov=backend.gaze --cov=backend.objects --cov=backend.perception --cov-fail-under=85
uv run pytest -m models -rs
uv run pytest -m camera
uv run python scripts/benchmark_pipeline.py --source 0 --duration 30
```

The downloader loaded all three pose variants and the face task, and ran YOLO inference through each of the three runtimes. A second run reused the existing weights and exports.

## Verification

| Check | Result |
| --- | --- |
| Full default pytest run | 27 passed, 3 skipped, 1 camera test deselected |
| Stream A directories | 21 passed, 3 skipped, 1 camera test deselected |
| Owned package statement coverage | **99.07%** (745 of 752 statements) |
| Real models | 1 passed, 3 skipped. The bundled Ultralytics bus image exercised all branches, with pose and YOLO person detections. |
| Physical webcam smoke test | 1 passed, five seconds on device 0 |
| Ruff lint and format | Both passed across the repository |
| Strict mypy on owned backend, scripts and tests | Passed across 26 files |
| Full-backend strict mypy | One lead-owned annotation error at `backend/core/testing.py:49`. The [contract request](../CONTRACT_REQUESTS.md) gives the proposed type. |

## Webcam benchmark

Both runs used the full pose model, up to two poses and two faces, and the default 640 px YOLOv8n OpenVINO export. Timing starts after one separately measured model-initialization frame. FPS includes live capture pacing. The dropped-frame count includes newer camera frames replacing unread frames between 5 FPS samples.

| Run | Total p50 | Total p95 | FPS | Warm-up |
| --- | ---: | ---: | ---: | ---: |
| [Initial](benchmark-20261203-1725.md) | 58.44 ms | 84.28 ms | 5.02 | 1.46 s |
| [Final](benchmark-20261203-1729.md) | 70.40 ms | 121.62 ms | 5.02 | 3.58 s |

The final run had zero branch failures, 355 superseded source frames, 105.4% average process CPU (one logical core = 100%) and 931.6 MiB peak sampled RSS. Its slowest frame took 168.72 ms.

## Deviations and limitations

- The worktree contains no human sample MP4s. The recorded focused-person, phone and off-screen gaze assertions skipped with filenames. The additional real-image test supplies an independent model-loading and person-detection check. [Recording instructions](../../../data/sample_videos/README.md)
- Reconnect timing and permanent-loss handling were verified with fake captures. The hardware run exercised DirectShow/MSMF webcam selection. A live RTSP endpoint was unavailable for a network-camera run.
- The shared-contract typing issue affects the full-backend mypy invocation. Stream A made no edits to shared types or settings.

## Commits

| Section | Commit |
| --- | --- |
| ML dependencies | `944b06e` |
| Capture | `8852402` |
| Pose | `a819196` |
| Gaze | `65d6599` |
| Objects | `00788ee` |
| Perception | `0f2a412` |
| Scripts and recording instructions | `ca06478` |
| Verification fixes | `79a69a7` |
| Tests | `2c371db` |
| Lead contract request | `89898bf` |
| Webcam measurements | `855827d` |
