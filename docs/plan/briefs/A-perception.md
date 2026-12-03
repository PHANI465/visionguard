# Brief A: Perception (Codex chat #1)

**Branch / worktree:** `feat/perception` at `..\yCiC-wt\perception`
**Goal:** `Frame` sources and a `Perceptor` that turns each frame into a `FusedFeatures` (pose + face/gaze + objects, fused), running on this **CPU-only Intel laptop** at p95 ≤ 150 ms per frame at 960 px.
**Read first:** `AGENTS.md`, `docs/plan/00-ANALYSIS.md` (D2, D3, D6, C2–C4, C12, C14), `backend/core/*.py` (your contracts), `backend/config.py`.

## You own

`backend/capture/ backend/pose/ backend/gaze/ backend/objects/ backend/perception/ scripts/download_models.py scripts/benchmark_pipeline.py tests/test_capture/ tests/test_pose/ tests/test_gaze/ tests/test_objects/ tests/test_perception/ models/README.md data/sample_videos/README.md` and the `[project.optional-dependencies].ml` + `[tool.uv]` sections of `pyproject.toml`.

## 1. Dependencies (do this first)

* Finalize the `ml` extra: `mediapipe`, `ultralytics`, `openvino`, `torch` (CPU wheels). **Known conflict:** mediapipe needs `opencv-contrib-python`, ultralytics needs `opencv-python`, and both ship `cv2`. Keep only `opencv-contrib-python`, e.g. `[tool.uv] override-dependencies = ["opencv-python; sys_platform == 'never'"]`. Verify `import cv2, mediapipe, ultralytics` all work in one venv.
* Python 3.11 (`uv sync --extra ml --group dev`).

## 2. `backend/capture/`

* `sources.py`: `WebcamSource`, `RtspSource`, `FileSource`, `BrowserSource`, each implementing `backend.core.protocols.FrameSource`, plus a factory `open_source(source_type, source_id, target_fps, settings) -> FrameSource`.
  * **Webcam** (`source_id` = device index): on Windows try `cv2.CAP_DSHOW`, then `CAP_MSMF`. Use `CAP_PROP_BUFFERSIZE=1`. A **background reader thread** always holds the latest frame, so latency never builds up. `read()` returns the newest frame at the target FPS (time-based sampling) and counts skipped frames.
  * **RTSP/HTTP**: same reader-thread design with `CAP_FFMPEG`. Reconnect with exponential backoff (0.5 s → 8 s, `settings.source_reconnect_max_attempts`), then `SourceError`.
  * **File** (`source_id` = path or upload id resolved under `settings.upload_dir`): no thread. Sample by frame index (`native_fps / target_fps` stride). **Timestamp = open-time + video position**, so rule durations work when processing faster than real time. Sets `exhausted` at the end. `is_live=False`.
  * **Browser**: `push_jpeg(data: bytes, received_ts: float) -> bool` (called by the API's ingest WebSocket from another thread). Decode with `cv2.imdecode` and keep only the newest frame (newest wins). `read()` blocks on a condition up to `timeout_s`. It must also expose `last_frame_age_s` (the API ends idle sessions after 60 s).
  * All sources: BGR→RGB, downscale so the longest side ≤ `settings.frame_max_side` (INTER_AREA), C-contiguous, monotonically increasing `sequence`.
* `buffer.py`: generic thread-safe `CircularBuffer[T]` (maxlen, append, snapshot list oldest→newest, len, clear).

## 3. `backend/pose/`

* `backend.py`: a small `PoseBackend` protocol (`detect(frame) -> list[PersonPose]`, `close()`) so RTMO can be added later. `MediaPipePoseBackend` uses **MediaPipe Tasks `PoseLandmarker`** (not the legacy `mp.solutions`) in `VIDEO` running mode with monotonic ms timestamps, `num_poses=settings.pose_max_persons`, and model file `models/pose_landmarker_{settings.pose_model}.task`. Build each person's bbox from visible landmarks (visibility ≥ 0.5, padded 10%). Sort the primary subject first (largest bbox area × centrality).
* `features.py`: `compute_pose_features(person) -> PoseFeatures`, pure NumPy and fully unit-tested with synthetic skeletons. Use the definitions in `PoseFeatures` docstrings, with shoulder width as the distance unit:
  * `hand_near_face`: either wrist/index within 0.8 shoulder-widths of the nose.
  * `hand_near_ear`: either wrist within 0.6 of the same-side ear, and the wrist is above the shoulder.
  * `reaching`: arm extension > 0.85 with the wrist outside the shoulder span by > 0.5.
  * Posture: `turning` if |body_yaw_proxy| > 0.35; `slouching` if torso lean > 20° or the nose drops below 0.35 shoulder-widths above the shoulder line; else `upright`. `unknown` if shoulders aren't visible.
  * Put every threshold in a module-level frozen dataclass `PoseThresholds` (no magic numbers inline).

## 4. `backend/gaze/`

* `face.py`: `MediaPipeFaceBackend` using **Tasks `FaceLandmarker`** in VIDEO mode, `num_faces=settings.face_max_faces`, `output_facial_transformation_matrixes=True`, `output_face_blendshapes=True`. It runs on the **full frame**, in parallel with pose (C4).
* `estimator.py`: `GazeEstimator.update(face_result, sequence) -> GazeResult`:
  * Head pose (yaw/pitch/roll) from the 4×4 facial transformation matrix (document the Euler convention and match the sign conventions in `backend/core/types.py`).
  * Iris offset from landmarks 468–477 relative to eye corners (33/133, 362/263) and lids (159/145, 386/374), each axis in -1..1.
  * EAR from 6-point eyes (L: 33,160,158,133,153,144; R: 362,385,387,263,373,380). MAR from 78/308 (width) and 13/14, 82/87, 312/317 (heights). `eyes_closed` = EAR < 0.2 OR blendshape eyeBlink avg > 0.5.
  * **Baseline-relative gaze (C14):** keep a running median of effective yaw/pitch over the first `settings.baseline_window_seconds` while the face is present, and measure angles relative to it (this absorbs camera placement). Effective angle = head angle + 25° × iris offset (tunable). `gaze_region`: 3×3 grid with ±12° yaw / ±10° pitch cell boundaries. `off_screen` = |eff_yaw| > 30° or eff_pitch < -25° or > 20°.
  * `stability` = 1 − clip(std of effective yaw/pitch over the last 10 frames / 15°, 0, 1).
  * The primary face is the one whose bbox best matches the primary pose's head (nose/ears), else the largest.

## 5. `backend/objects/`

* `classes.py`: COCO → `ObjectClass` mapping: `person→PERSON`, `cell phone→PHONE`, `book→BOOK`, `laptop→SECOND_SCREEN`, `tv→SECOND_SCREEN`. A custom model's class names map 1:1 by name (`earbuds`, `cheat_sheet`, `id_card`, `unauthorized_device`, `phone`, `book`, `second_screen`). Make the mapping overridable.
* `detector.py`: `YoloObjectDetector` (Ultralytics) with backend selection by `settings.object_backend`: `auto` prefers `models/{object_model}_openvino_model/`, then `.onnx`, then `.pt`. Use `model.track(..., persist=True, tracker="bytetrack.yaml", conf=settings.object_confidence, imgsz=settings.object_imgsz, verbose=False)`. **One detector instance per session** (tracker state lives in the predictor). Returns `ObjectsResult` (persons split out, `person_count`).

## 6. `backend/perception/`

* `fusion.py`: `fuse(pose, gaze, objects, frame) -> FusedFeatures`. Write the vector **exactly** per `backend/core/features.py` (layout v1, 114 dims, normalization described there). Derive `Signals`:
  * `phone_near_hand`: phone bbox expanded 25% contains any visible wrist/index/thumb.
  * `phone_near_face`: phone bbox within 1.0 face-height of the face bbox.
  * `mouth_open`: MAR > 0.5.
  * `*_visible`: class present with confidence ≥ `settings.object_confidence`.
  * `person_count`: max(YOLO persons, poses).
  * `face_count` from the face backend.
  * Put the thresholds in a `FusionThresholds` dataclass.
* `perceptor.py`: `DefaultPerceptor(settings)` implementing `Perceptor`. Run pose, face and object branches **concurrently** in a `ThreadPoolExecutor(3)`. Record `latency_ms` per branch plus `fusion` and `total`. **Graceful degradation:** if a branch raises, log it (structlog), count it, and substitute an empty result for that frame. After 10 consecutive failures, re-create that backend. Provide `build_perceptor(settings) -> Perceptor`.
* `draw.py`: `draw_overlay(image_rgb, fused, severity: float) -> np.ndarray` (skeleton via `POSE_CONNECTIONS`, face box + gaze arrow, object boxes + labels, severity bar). Used by the MJPEG preview and the data collector.
* `overlay.py`: `to_overlay_event(session_id, fused, severity, level) -> OverlayEvent` (from `backend.core.events`): 33 × (x, y, visibility) and bboxes as lists.

## 7. Scripts

* `scripts/download_models.py`: idempotent. Downloads MediaPipe `pose_landmarker_{lite,full,heavy}.task` and `face_landmarker.task` (official `storage.googleapis.com/mediapipe-models/...` URLs) and `yolov8n.pt`, then **exports OpenVINO** (`format="openvino"`, also ONNX). Verifies the files load. `--only pose|face|objects`. Writes `models/README.md` listing sources and licenses (note **Ultralytics AGPL-3.0**).
* `scripts/benchmark_pipeline.py --source 0|path --duration 60 --fps 5`: runs source + perceptor, prints and writes `docs/plan/reports/benchmark-<YYYYMMDD-HHMM>.md` with per-branch p50/p95/max, end-to-end FPS, dropped frames, CPU% and RAM (psutil). Compare `object_backend` torch vs openvino in one run with `--compare-backends`.

## 8. Tests (≥ 85% coverage on your packages)

* Pure-math unit tests with synthetic landmarks for pose features, EAR/MAR, head-pose Euler extraction (build a known rotation matrix), iris offset, gaze region/off-screen, baseline-relative median, fusion vector layout (assert each slot via `FEATURE_INDEX`), and signal derivation.
* Sources: generate a small synthetic MP4 in `tmp_path` with `cv2.VideoWriter` (moving rectangle, 30 fps, 3 s) and test FileSource sampling, timestamps, exhaustion and downscale. Test `BrowserSource` with JPEG bytes from `cv2.imencode` (newest wins, timeout, age). Test the webcam/RTSP reconnect logic with a fake `cv2.VideoCapture` (monkeypatch), including backoff and `SourceError`.
* Perceptor: fake backends test concurrency, latency keys, branch-failure degradation and backend re-creation.
* `@pytest.mark.models`: real MediaPipe/YOLO on frames from `data/sample_videos/*.mp4`. Skip with a clear reason if missing. Assert ≥1 person on `focused.mp4`, phone detected in `phone.mp4`, face off-screen during `look_away.mp4`.
* `@pytest.mark.camera`: a 5-second live webcam smoke test (deselected by default).

## 9. Human shot list → write it into `data/sample_videos/README.md`

Record with the laptop webcam, ~720p, normal room light, MP4: `focused.mp4` (60 s typing/looking at screen), `phone.mp4` (20 s focused → 15 s texting → 10 s phone at ear), `look_away.mp4` (3× turning head >30° for 6 s), `second_person.mp4` (a second person enters for 10 s), `absent.mp4` (leave for 15 s, return), `book.mp4` (read a book/notes held in view for 20 s).

## Acceptance

* `uv run pytest tests/test_capture tests/test_pose tests/test_gaze tests/test_objects tests/test_perception` is green. With models downloaded, `-m models` is green too.
* `uv run python scripts/benchmark_pipeline.py --source 0 --duration 30` on this laptop: **p95 total ≤ 150 ms**, ≥ 4.8 FPS at target 5. Commit the report.
* ruff + mypy (strict) clean for owned paths. Commit on `feat/perception`. Write `docs/plan/reports/A-perception.md`.
