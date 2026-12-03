# VisionGuard spec analysis (lead review)

Source: `docs/VisionGuard-spec.md` (converted from `docs/VisionGuard-spec.docx`, 2026-12-03).
Reviewer: Claude (project lead). This file records what the spec gets right, where it contradicts itself, what it leaves out, and the decision taken for each point. `01-PLAN.md` is built on these decisions.

## 1. What the spec is

The spec describes two products:

| Part | Lines (approx.) | Product described |
|---|---|---|
| Overview → Development Setup | 1–1085 | **Original VisionGuard.** Single webcam/file/RTSP feed, per-subject activity classification, rule + baseline anomaly scoring, FastAPI + Postgres + Redis, React dashboard. Profiles: exam, workspace, self-track, security, call center. |
| Modules 10–12, Models 6–9, Detection catalog | scattered | **Research wishlist.** Audio/whisper, micro-expressions/DISC, re-ID, VLM, MA-52 micro-actions, SOTA algorithm table. |
| Phased Feature-Recovery Plan | 1209–1331 | **A different pilot.** Fixed surveillance camera, "after-hours entry alert / room occupancy" profiles from a *revised product document that is not included*, RTMO + NVIDIA Triton + TensorRT, 44-week roadmap. |

**Decision D1 (scope):** we build the **original VisionGuard** (parts 1–9 plus API, DB and dashboard) completely, as Milestone M1. Then, in M2–M3, we add the research items that pass the spec's own three tests: published accuracy figures, an open-source implementation, and the ability to run on our hardware. We follow the recovery plan's cuts: no speech transcription, no "deception detection", and no standalone productivity score for the workplace profile.

## 2. Hardware reality (this changes several spec choices)

Dev machine: Intel i5-1240P, Intel Iris Xe iGPU, 16 GB RAM, Windows 11, **no NVIDIA GPU**.

| Spec assumption | Reality | Decision |
|---|---|---|
| CUDA / TensorRT / Triton / RTMO | Not possible | **D2:** CPU inference. Use MediaPipe Tasks (XNNPACK), and run YOLO through **OpenVINO** (Intel CPU/iGPU) via Ultralytics export. Put pose behind a `PoseBackend` interface so RTMO can be added later on a GPU box. |
| <100 ms per frame | GPU numbers | **D3:** the CPU budget is p95 ≤ 150 ms per frame at 5 FPS. Pose, face and objects run in parallel threads. |
| Local VLM (Qwen2.5-VL-3B, InternVL) | Too slow on CPU | **D4:** the VLM layer (M3) uses the **Claude API (vision)**. It is opt-in, sends only frames that were already flagged, is off by default, and needs an explicit privacy toggle. |
| Training TSM/SlowFast, YOLO fine-tune, OSNet | Not on this laptop | **D5:** CPU-trainable models only on the laptop (a small GRU/TCN over feature sequences). YOLO fine-tuning ships as a script plus a Colab/Kaggle notebook. |
| Webcam from the Docker backend | Docker on Windows can't see USB cameras | **D6:** the backend runs **natively** (uv venv); Docker runs only Postgres + Redis in dev. Add a **`browser` source type**: the dashboard captures the webcam with `getUserMedia` and streams JPEG frames over WebSocket. That is also the correct design for remote proctoring. |

## 3. Internal contradictions and technical errors

| # | Issue | Why it matters | Decision |
|---|---|---|---|
| C1 | Activity model is "TSM/SlowFast, transfer from Kinetics-400", but its input is a **30×109 feature-vector sequence**. | TSM/SlowFast/Kinetics are pixel-video models, and their pretrained weights are useless on keypoint vectors. | **Small temporal model on features** (GRU or 1-D TCN, about 100k params, CPU-trainable), plus a **deterministic heuristic classifier** that works on day 1 with zero training data. The trained model takes over only when it is present and confident. |
| C2 | Feature vector "99 + 5 + N booleans = 109", but 8 object classes are listed. | Dimension mismatch | Explicit, versioned `FEATURE_SCHEMA` in `backend/core/features.py` (v1 = **114 dims**). |
| C3 | Pose is 33 MediaPipe landmarks; the recovery plan uses RTMO's 17 COCO keypoints. | Breaks the feature schema | v1 = MediaPipe 33. Any RTMO adapter maps to a new schema version. |
| C4 | "Gaze branch: Face Mesh crop from pose model's face detection" while also claiming the branches run in parallel. | Hidden serial dependency | MediaPipe **FaceLandmarker runs on the full frame** and returns its own facial transformation matrix (head pose), so all 3 branches run in parallel. |
| C5 | Rule scores are called "+0.8 severity increment" (additive) in one place and "max(all triggered rule scores)" in another. | Ambiguous scoring | **max()**, as in the final formula. |
| C6 | Severity: 3 thresholds (low/medium/high) in one place, 4 colors (green/yellow/orange/red) in another. | UI/API mismatch | Levels are `none/low/medium/high`. The UI maps them to green/yellow/orange/red. |
| C7 | Baseline = multivariate Gaussian over the first 60 s of 99+ dims → Mahalanobis. | 300 samples × 100+ dims gives a singular covariance. If the subject cheats in the first minute, the baseline is poisoned. | Reduce to about 20 robust dims, use **Ledoit-Wolf shrinkage**, exclude frames where a rule fired, require ≥150 clean samples (extend the window if needed), and map d² with a **chi-square CDF** (not an ad-hoc sigmoid). |
| C8 | Window "2–4 s" in one place, "30 frames = 6 s" in another. | Inconsistent | Window 30 frames (6 s @ 5 FPS), stride 5 (1 Hz), configurable. |
| C9 | `absent` and `multiple_people` are listed as classifier labels. | These are counting facts, not learned patterns. | Derived deterministically from person/face counts. They override the model. |
| C10 | Frontend uses a **Socket.IO** client; the backend uses native FastAPI WebSocket at `ws://host/ws/session/{id}`. | Socket.IO can't talk to a plain WebSocket. | **Native WebSocket** plus a small reconnecting hook (exponential backoff). Drop Socket.IO. |
| C11 | Event bus is both "in-process asyncio" and "Redis pub/sub". | Both are needed, for different jobs | In-process async bus inside the API process (DB writer, webhook dispatcher), plus a Redis publisher for fan-out to WebSocket clients (works across processes and replicas). |
| C12 | Webcam overlay is drawn on a `<video>` MediaStream. | Only works when the browser is on the same machine as the camera. | Backend sends an `overlay` WS message (normalized keypoints/boxes) at the frame rate. Browser-source sessions draw it over the local stream; server-side sources use an MJPEG preview endpoint. |
| C13 | Micro-expressions need ≥60 FPS, but the pipeline runs at 5 FPS. | Physically impossible | Cut from M1–M3. The spec's own recovery plan agrees. |
| C14 | "Gaze → screen coordinates via MLP trained on MPIIGaze/GazeCapture" | Screen mapping needs per-user calibration | M1: head pose + iris offset **relative to the session baseline** (absorbs camera placement), 3×3 region, off-screen flag. Optional 5-point calibration in M2. |
| C15 | Celery as the task queue | Celery doesn't support Windows prefork | Celery for report/reprocess/retention jobs, run with `--pool=solo` on Windows (prefork in Docker). Session reports can also run inline at session end. |

## 4. Gaps (features the UI needs but the spec's API/DB doesn't provide)

| Gap | Added |
|---|---|
| Settings → user management | `GET/POST/PATCH/DELETE /api/v1/users` (admin) |
| Settings → "test webhook" | `POST /api/v1/webhooks/{id}/test` |
| Settings → retention | `GET/PUT /api/v1/config/retention` + `app_settings` table + nightly purge job |
| Analytics → hour×weekday heatmap | `GET /api/v1/analytics/distraction-heatmap` |
| Event snapshot thumbnails | `GET /api/v1/events/{id}/snapshot` (auth-checked, face-blurred JPEG) |
| File sessions | `POST /api/v1/uploads` (multipart) → `source_id` |
| Browser camera | `WS /ws/ingest/{session_id}` (binary JPEG frames in) |
| Server-side preview | `GET /api/v1/sessions/{id}/preview.mjpg` |
| Ops | `GET /healthz`, `GET /readyz`, structured JSON logs, pipeline `status` WS messages (fps, p50/p95 latency, baseline progress) |
| Who may register? | First user becomes admin. Public registration only if `ALLOW_PUBLIC_REGISTRATION=true`; otherwise admins create users. |
| WS auth | Browsers can't set headers on WS, so JWT goes in the `?token=` query param. |
| Webhook security | HMAC-SHA256 signature header, retries with backoff, SSRF guard (block private IPs unless allowed), per-hook secret shown once |
| Contract sync FE↔BE | Frontend types generated from `/openapi.json` with `openapi-typescript`. MSW mocks until the backend is live. |
| Spec profiles vs files | Spec names 5 profiles but ships 3 JSON files. M1: exam_strict, workspace_balanced, self_track. M2: security_strict, call_center. |

## 5. Data and licensing risks (no agent can code these away)

* **Training data is the real bottleneck.** The spec's 10+ h of labeled sessions and 2k–5k images per custom class have to be recorded by a human. Mitigation: heuristics, COCO-pretrained classes (person, cell phone, book, laptop, tv), and the classifier abstraction let M1 run **with zero custom data**. A labeled-recording tool (`scripts/collect_training_data.py`) makes collection cheap.
* **Classes missing from COCO**: earbuds, cheat_sheet, id_card, unauthorized_device. They stay disabled until a custom model is trained (fine-tune script + notebook ships in M1).
* **Licenses:** Ultralytics YOLO is **AGPL-3.0**: fine for an open-source or portfolio project, but a commercial closed deployment needs an Ultralytics license or a swap (e.g. RT-DETR via HF, YOLOX Apache-2.0). Market-1501 and CAS(ME)² are research-only. MSMT17 has been withdrawn by its authors. Flag these before any commercial use.
* **Privacy/legal:** biometric and behavioral monitoring falls under GDPR Art. 9, BIPA, and EU AI Act rules (emotion recognition in workplaces and education is *prohibited* in the EU since Feb 2025). This is one more reason micro-expression/"stress" analysis stays out of the workplace and exam profiles. Built-in protections: consent banner on session start, no raw frames stored by default, face blur on snapshots, retention purge, session-scoped embeddings only.

## 6. What the spec gets right (kept as-is)

Layered event-driven architecture, module boundaries, REST surface, the DB tables (extended, not replaced), rule profiles as JSON, the privacy-first retention defaults, the evaluation plan (per-class P/R/F1, AUC, rule-only vs hybrid comparison), and the dashboard page set.
