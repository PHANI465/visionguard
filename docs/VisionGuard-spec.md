# VisionGuard — Video Activity Monitoring & Anomaly Detection

Dec 3, 2026 · @Phaneendra Gavara

## Project Overview

VisionGuard is a real-time video activity monitoring system that uses computer vision and deep learning to detect anomalies, classify activities, and generate time-based analytics from webcam or surveillance feeds.

**What it does:**

* Watches a live or recorded video feed and classifies what the subject is doing second-by-second
* Flags anomalous behaviors (cheating gestures, phone use, looking away, unauthorized objects) with configurable severity
* Produces a time-breakdown report: what percentage of a session was spent on each activity category
* Sends real-time alerts via WebSocket and optional webhooks when anomalies cross a threshold

**Who it's for:**

* Online exam proctoring platforms (universities, certification bodies)
* Workplace productivity monitoring (remote teams, call centers)
* Security and compliance (restricted areas, lab environments)
* Self-monitoring (students or remote workers tracking their own focus)

**Key capabilities:**

| Capability | How it works |
| --- | --- |
| Pose estimation | MediaPipe / YOLO-Pose skeleton tracking for body and hand position |
| Gaze tracking | Head pose + iris landmarks to estimate where the subject is looking |
| Object detection | YOLOv8 to flag phones, notes, second screens, unauthorized items |
| Activity classification | Temporal action recognition on pose + gaze sequences |
| Anomaly scoring | Rule engine + learned baseline deviation scoring per session |
| Analytics | Per-session and aggregate reports with activity-time breakdowns |

## System Architecture

VisionGuard follows a modular, event-driven architecture with four layers:

**1. Ingestion Layer** — Captures frames from webcam, RTSP streams, or uploaded video files. Handles frame sampling (configurable FPS), buffering, and format normalization.

**2. Processing Layer** — Runs the ML pipeline on each frame or frame window:

* Pose Estimator → skeleton keypoints
* Gaze Tracker → head pose + iris direction
* Object Detector → bounding boxes for flagged items
* Activity Classifier → temporal window classification
* Anomaly Scorer → combines signals into a severity score

**3. Application Layer** — REST API + WebSocket server. Manages sessions, stores results, enforces rules, and pushes real-time alerts.

**4. Presentation Layer** — React dashboard for live monitoring, session review, and analytics.

### Data flow

Camera/Video → Frame Sampler → [Pose, Gaze, Object Detection] (parallel)
 ↓
 Feature Fusion → Activity Classifier → Anomaly Scorer
 ↓
 Event Bus → { DB Writer, WebSocket Alerts, Webhook Dispatcher }
 ↓
 REST API ← Dashboard

### Component interaction

| Component | Input | Output | Communicates with |
| --- | --- | --- | --- |
| Frame Sampler | Raw video stream | Normalized frames at target FPS | Pose, Gaze, Object modules |
| Pose Estimator | Single frame | 33 body keypoints + confidence | Feature Fusion |
| Gaze Tracker | Face crop | Yaw/pitch angles + iris coords | Feature Fusion |
| Object Detector | Single frame | Bounding boxes + class labels | Feature Fusion |
| Feature Fusion | All detector outputs | Combined feature vector per frame | Activity Classifier |
| Activity Classifier | Sliding window of fused features | Activity label + confidence | Anomaly Scorer |
| Anomaly Scorer | Activity + rules + baseline | Severity score (0–1) + flags | Event Bus |
| Event Bus | Scored events | Routed messages | DB, WebSocket, Webhooks |
| REST API | HTTP requests | JSON responses | DB, Dashboard |
| Dashboard | API + WebSocket | Visual UI | End user |

## Core Modules

### 1. visionguard.capture — Video Ingestion

* Opens webcam (OpenCV VideoCapture), RTSP streams, or file paths
* Configurable target FPS (default: 5 fps for real-time, full FPS for recorded)
* Frame resizing and normalization (BGR → RGB, resize to model input)
* Circular frame buffer for temporal models (last N frames)
* Graceful reconnection on stream drops

### 2. visionguard.pose — Pose Estimation

* MediaPipe Pose (33 landmarks) for body skeleton; fallback to YOLO-Pose for multi-person
* Outputs: normalized (x, y, z, visibility) per landmark per frame
* Key derived signals:
  + Shoulder/hip alignment → posture classification (upright, slouching, turning)
  + Hand position relative to face/desk → gesture flags (hand near ear = phone call, hand on face = resting)
  + Arm extension vectors → reaching/passing detection

### 3. visionguard.gaze — Gaze Tracking

* MediaPipe Face Mesh (468 landmarks) for head pose (yaw, pitch, roll)
* Iris landmark tracking for fine-grained gaze direction
* Outputs: gaze vector (screen region), off-screen flag, gaze stability score
* Thresholds: >30° yaw sustained for >2s = "looking away" event

### 4. visionguard.objects — Object Detection

* YOLOv8-nano or YOLOv8-small for speed/accuracy balance
* Target classes: cell phone, book/notes, second laptop/monitor, earbuds, paper, ID card
* Custom-trained on exam/workspace context (fine-tuned from COCO weights)
* Outputs: bounding boxes, class, confidence; tracked across frames with ByteTrack

### 5. visionguard.activity — Activity Classification

* Temporal Shift Module (TSM) or SlowFast network on sliding windows (2–4 seconds)
* Input: fused feature vectors (pose keypoints + gaze angles + object presence)
* Activity labels: focused\_work, reading, writing, talking, phone\_use, looking\_away, reaching, idle, absent, multiple\_people
* Confidence threshold for label assignment (default: 0.6)

### 6. visionguard.anomaly — Anomaly Scoring

* Two-stage scoring:
  + **Rule engine**: hard-coded rules (phone detected = +0.8, looking away >5s = +0.5, second person in frame = +0.9)
  + **Baseline deviation**: per-session learned baseline; a Gaussian model of pose/gaze features during the first 60s, then Z-score deviation
* Combined severity score: max(rule\_score, deviation\_score) clamped to [0, 1]
* Configurable thresholds: low (0.3), medium (0.6), high (0.8)
* Event generation: each threshold crossing creates a timestamped AnomalyEvent

### 7. visionguard.events — Event Bus

* In-process async event bus (Python asyncio)
* Subscribers: database writer, WebSocket broadcaster, webhook dispatcher, logger
* Event types: ActivityChanged, AnomalyDetected, SessionStarted, SessionEnded
* Backpressure: event queue with configurable max depth (default: 1000)

### 8. visionguard.api — REST + WebSocket Server

* FastAPI application with versioned routes (/api/v1/)
* WebSocket endpoint for live event streaming
* Authentication: JWT tokens with role-based access (admin, monitor, viewer)
* Rate limiting and request validation via Pydantic models

### 9. visionguard.dashboard — Frontend

* React + TypeScript SPA
* Real-time video feed overlay with pose skeleton and bounding boxes
* Activity timeline visualization (stacked bar per session)
* Alert feed with severity color-coding
* Session history with filtering and search
* Analytics charts (Chart.js or Recharts)

### 10. visionguard.audio — Audio Analysis

* **Purpose**: Detect speech, whispering, and anomalous audio events that visual analysis alone would miss. Critical for exam proctoring (detecting verbal communication of answers) and workplace monitoring (phone calls, unauthorized conversations).
* **Key components**:
  + **Whisper detection**: LSTM neural network trained on log-filterbank energy (LFBE) acoustic features to distinguish whispered speech from normal speech and background noise. Operates on 25ms frames with 10ms hop, classifying each frame as whisper/speech/silence.
  + **Speech transcription with keyword flagging**: Real-time speech-to-text using Whisper (OpenAI) or Vosk for on-device inference. Transcribed text is scanned against configurable keyword lists (e.g., "answer", question numbers, subject-specific terms). Flags sustained speech duration — continuous speech > N seconds triggers an alert.
  + **Audio anomaly detection**: Spectral subtraction for noise removal → adaptive filtering → feature extraction using MFCCs (13 coefficients + deltas) and deep audio embeddings (OpenL3). Anomaly scoring via one-class SVM on the embedding space, trained on baseline "normal" audio per environment.
  + **Audio event classification**: Classify events like phone ringing, door opening/closing, keyboard typing, paper rustling using a lightweight CNN on mel-spectrograms (AudioSet-pretrained YAMNet or PANNs).
* **Integration**: Audio anomaly scores are fused with visual anomaly scores in the Anomaly Scoring module. Audio events appear as timestamped entries in the activity log alongside visual activities.
* **Hardware**: Standard USB microphone or webcam built-in mic. Sampling at 16 kHz mono. Processing latency target: < 200ms per 1-second chunk.

### 11. visionguard.micro — Micro-Expression & Micro-Gesture Analysis

* **Purpose**: Detect involuntary facial micro-expressions and body micro-gestures that indicate stress, deception, or emotional states. Micro-expressions last 40–200ms and are difficult to suppress consciously, making them valuable signals for detecting cheating attempts or high-stress behaviors.
* **Key components**:
  + **Micro-expression detection**: Uses the existing Face Mesh 468-landmark output and applies temporal differencing at high frame rates (≥60 FPS ideal) to detect rapid, involuntary facial muscle movements. Targets the 7 universal micro-expression categories: happiness, sadness, surprise, fear, anger, disgust, contempt.
  + **Digital Image Speckle Correlation (DISC)**: Computes sub-pixel displacement fields between consecutive face crops to detect facial muscle micro-movements invisible to the naked eye. Requires ≥720p face region.
  + **Optical flow on face ROI**: Dense optical flow (Farneback or RAFT) on cropped face region to quantify micro-movement magnitude and direction per facial action unit (AU) region.
  + **Body micro-gesture recognition**: Tracks 52 micro-action categories across 7 body parts (head, face, hands, arms, shoulders, legs, feet) using the pose estimation output. Based on MA-52 micro-action taxonomy. Detects fidgeting, self-touching, rhythmic movements, and other stress indicators.
  + **iMiGUE-style identity-free analysis**: Processes gesture patterns without storing identity-linked biometric data, outputting only behavioral classification labels.
* **Output**: Stress/deception probability score (0–1) per person per time window. Micro-expression event log with timestamps and AU activations. Body micro-gesture frequency heatmap.
* **Privacy note**: All micro-expression data is processed in real-time and not stored as biometric templates. Only aggregate behavioral scores are persisted.

### 12. visionguard.reid — Person Re-Identification & Tracking

* **Purpose**: Maintain persistent person identity across camera views, occlusion events, and re-entries (e.g., a person leaving the frame and returning). Enables accurate per-person time tracking, seat absence/return detection, and cross-camera activity correlation.
* **Key components**:
  + **Appearance feature extraction**: ResNet-50 or OSNet backbone trained on person re-identification datasets (Market-1501, MSMT17). Extracts a 256-dim or 512-dim appearance embedding per detected person bounding box.
  + **BYTETracker integration**: Extends the existing ByteTrack object tracker with appearance-based re-identification. When a track is lost (person leaves frame or is occluded), the re-ID module stores the last N appearance embeddings. On new detections, cosine similarity matching against stored embeddings re-links the person to their original track ID.
  + **Seat assignment & absence detection**: Maps each person's initial position to a seat/station ID. Detects departure events (person bounding box disappears from assigned region for > T seconds) and return events. Logs absence duration per person.
  + **Cross-camera handoff**: For multi-camera setups, matches person embeddings across camera views to maintain a single identity. Uses Hungarian algorithm for optimal assignment with appearance + spatial constraints.
* **Output**: Persistent person ID maintained across occlusions and re-entries. Per-person seat occupancy timeline (present/absent/away). Absence duration logs with departure and return timestamps.
* **Privacy**: Appearance embeddings are stored only for the duration of a monitoring session and purged on session end. No face recognition or identity linking to external databases.

## Tech Stack

| Layer | Technology | Why |
| --- | --- | --- |
| Language | Python 3.11+ | ML ecosystem, async support, rapid prototyping |
| Web Framework | FastAPI | Async, WebSocket native, auto OpenAPI docs, Pydantic validation |
| ML / CV | MediaPipe, Ultralytics YOLOv8, PyTorch | Pose/face/iris from MediaPipe; object detection from YOLO; PyTorch for custom models |
| Video I/O | OpenCV (cv2) | Universal webcam/RTSP/file capture, frame manipulation |
| Temporal Models | PyTorch (TSM / SlowFast) | Sliding-window activity classification on pose+gaze sequences |
| Object Tracking | ByteTrack | Lightweight multi-object tracker for frame-to-frame ID persistence |
| Database | PostgreSQL 16 | Relational storage for sessions, events, analytics; JSONB for flexible metadata |
| ORM | SQLAlchemy 2.0 + Alembic | Async ORM with migration management |
| Cache / Pub-Sub | Redis | Frame feature caching, real-time pub/sub for event bus, rate limiting |
| Task Queue | Celery (Redis broker) | Background tasks: report generation, video re-processing, model retraining triggers |
| Frontend | React 18 + TypeScript + Vite | SPA dashboard with real-time updates |
| Charts | Recharts or Chart.js | Activity timelines, analytics visualizations |
| Real-time UI | Socket.IO client | WebSocket connection for live alerts and feed overlay |
| Styling | Tailwind CSS + shadcn/ui | Consistent, accessible UI components |
| Auth | PyJWT + bcrypt | JWT-based API auth with hashed passwords |
| Containerization | Docker + Docker Compose | Reproducible dev/prod environments |
| CI/CD | GitHub Actions | Automated testing, linting, Docker builds |
| Testing | pytest + pytest-asyncio | Backend unit/integration tests |
| Linting | Ruff + mypy | Fast linting and type checking |
| Docs | MkDocs | Auto-generated API and project documentation |

## Data Pipeline

The pipeline processes video in near-real-time with configurable latency targets.

### Pipeline stages

**Stage 1: Frame Acquisition**

* Source: webcam (USB/built-in), RTSP stream URL, or video file path
* Sampling: adaptive — 5 FPS for real-time monitoring, native FPS for recorded analysis
* Output: Frame(image: ndarray, timestamp: float, source\_id: str, sequence: int)

**Stage 2: Parallel Feature Extraction** (runs concurrently)

* **Pose branch**: Frame → MediaPipe Pose → 33 keypoints (x, y, z, visibility)
* **Gaze branch**: Frame → Face Mesh crop → head pose (yaw, pitch, roll) + iris coords
* **Object branch**: Frame → YOLOv8 inference → bounding boxes + class labels
* Synchronization: results keyed by (source\_id, sequence) and merged once all branches complete

**Stage 3: Feature Fusion**

* Combines pose keypoints (99 floats), gaze vector (5 floats), and object flags (N booleans) into a single feature vector
* Pushes vector into a sliding window buffer (default: 30 frames = 6 seconds at 5 FPS)
* Caches latest vector in Redis for quick dashboard queries

**Stage 4: Temporal Classification**

* Sliding window of fused vectors → Activity Classifier (TSM or SlowFast)
* Output: ActivityLabel with confidence score
* Classification runs every 1 second (5-frame stride at 5 FPS)

**Stage 5: Anomaly Scoring + Event Emission**

* Activity label + raw features → Rule Engine (hard flags) + Baseline Deviation (Z-score)
* Combined score → threshold check → AnomalyEvent if above threshold
* All events (anomaly or not) written to PostgreSQL and published to Redis pub/sub

**Stage 6: Distribution**

* Redis pub/sub → WebSocket broadcaster (live dashboard)
* Redis pub/sub → Webhook dispatcher (external integrations)
* PostgreSQL → REST API (historical queries, reports)

### Latency budget (real-time mode)

| Stage | Target | Notes |
| --- | --- | --- |
| Frame capture | <5 ms | OpenCV VideoCapture |
| Pose estimation | <30 ms | MediaPipe GPU mode |
| Gaze tracking | <15 ms | Runs on face crop, smaller input |
| Object detection | <25 ms | YOLOv8-nano on GPU |
| Feature fusion | <2 ms | NumPy concatenation |
| Classification | <20 ms | Lightweight TSM head |
| Anomaly scoring | <5 ms | Rule eval + Z-score |
| **Total per frame** | **<100 ms** | **Allows ~10 FPS processing headroom** |

### Data retention

* Raw frames: not stored by default (privacy). Optional: save flagged frames (anomaly score > threshold) as JPEG with face blurring
* Feature vectors: stored per session in PostgreSQL JSONB (compressed)
* Events: retained indefinitely (small footprint)
* Session summaries: auto-generated on session end, stored as structured reports

## ML Models & Approaches

### Model 1: Pose Estimation

* **Model**: MediaPipe BlazePose (primary), YOLO-Pose v8 (multi-person fallback)
* **Input**: RGB frame (256×256 for MediaPipe, 640×640 for YOLO)
* **Output**: 33 body landmarks with (x, y, z, visibility) each
* **Training**: Pre-trained; no custom training needed
* **Derived features**: shoulder angle, torso lean, hand-to-face distance, arm extension angle, body orientation

### Model 2: Gaze Estimation

* **Model**: MediaPipe Face Mesh (468 landmarks) + custom gaze regression head
* **Input**: Face crop from pose model's face detection
* **Output**: Head pose (yaw, pitch, roll in degrees), iris position (normalized x, y), estimated screen region (3×3 grid)
* **Custom head**: Small MLP trained on gaze datasets (MPIIGaze, GazeCapture) to map face landmarks to screen coordinates
* **Derived features**: gaze stability (variance over window), off-screen duration, screen region heatmap

### Model 3: Object Detection

* **Model**: YOLOv8n (nano) or YOLOv8s (small)
* **Input**: RGB frame (640×640)
* **Output**: Bounding boxes with class and confidence
* **Custom training**: Fine-tune from COCO pretrained weights on a custom dataset of exam/workspace objects
* **Target classes**: phone, earbuds, cheat\_sheet, book, second\_screen, unauthorized\_device, id\_card, hand\_gesture
* **Dataset plan**: ~2000–5000 images per class, mix of real captures + synthetic augmentation (Albumentations)
* **Tracking**: ByteTrack for frame-to-frame object ID persistence (avoid duplicate alerts for same phone)

### Model 4: Activity Classification

* **Architecture**: Temporal Shift Module (TSM) with ResNet-18 backbone, or MoViNet-A2 for mobile
* **Input**: Sliding window of fused feature vectors (30 frames × 109 features)
* **Output**: One of 10 activity labels + confidence
* **Activity labels**: focused\_work, reading, writing, talking, phone\_use, looking\_away, reaching, idle, absent, multiple\_people
* **Training data**: Record labeled sessions (self + volunteers), augment with time-warping and feature dropout
* **Training approach**: Transfer learning from Kinetics-400 pretrained TSM, fine-tune classification head + last 2 blocks

### Model 5: Anomaly Scoring (Hybrid)

* **Rule Engine** (deterministic):
  + Each rule maps a condition to a severity increment: phone\_detected → +0.8, looking\_away\_>5s → +0.5, second\_person → +0.9, hand\_near\_face\_>10s → +0.3
  + Rules are configurable per use case (exam rules differ from workspace rules)
  + Score: max(all triggered rule scores)
* **Baseline Deviation** (statistical):
  + First 60 seconds of a session: collect pose/gaze feature vectors, fit a multivariate Gaussian (mean + covariance)
  + Subsequent frames: compute Mahalanobis distance from baseline
  + Convert to Z-score, map to [0, 1] severity via sigmoid
  + Catches novel anomalies not covered by explicit rules
* **Final score**: max(rule\_score, deviation\_score) clamped to [0, 1]

### Training & evaluation strategy

* **Metrics**: per-class precision/recall/F1 for activity classification, AUC-ROC for anomaly scoring
* **Validation**: 80/10/10 train/val/test split, stratified by activity label
* **Baseline comparison**: rule-only vs. hybrid (rule + learned) to justify complexity
* **Continuous improvement**: log misclassified events for periodic model retraining

### Model 6: Whisper/Audio Anomaly Detection

* **Architecture**: Two-stage pipeline. Stage 1: LSTM classifier (2 layers, 128 hidden units) on log-filterbank energy (LFBE) features for whisper vs. speech vs. silence classification. Stage 2: One-class SVM on OpenL3 deep audio embeddings (512-dim) for general audio anomaly detection.
* **Training data**: For whisper detection — wTIMIT dataset (whispered TIMIT) + self-collected whisper samples in exam/office environments. For audio anomaly — baseline "normal" audio collected per deployment environment (30–60 min of typical ambient sound).
* **Features**: 40-dim LFBE computed on 25ms frames with 10ms hop. 13 MFCCs + delta + delta-delta for the SVM path. OpenL3 embeddings from 1-second audio windows.
* **Performance targets**: Whisper detection: >90% recall, <5% false positive rate. Audio anomaly: AUC >0.85 on held-out environment-specific test sets.
* **Inference**: CPU-only. LSTM runs in <5ms per frame. OpenL3 embedding extraction ~50ms per 1s window. Total audio pipeline latency <200ms.

### Model 7: Micro-Expression Recognition

* **Architecture**: Two approaches available. (A) Temporal convolutional network (TCN) on face landmark displacement sequences — takes the 468-landmark face mesh output, computes frame-to-frame displacement vectors, and classifies micro-expression type via 1D convolutions over sliding temporal windows (200ms). (B) 3D-CNN (SlowFast variant) on cropped face ROI video clips for direct pixel-level micro-expression recognition.
* **Training data**: CAS(ME)², SAMM, CASME II composite datasets. Data augmentation via temporal interpolation (TIM) to handle extreme class imbalance (micro-expressions are rare events). Optional: Digital Image Speckle Correlation (DISC) pre-processing to amplify sub-pixel movements.
* **Output**: 7-class micro-expression label + confidence score. Facial Action Unit (AU) activation vector per frame. Aggregate stress/deception probability score per person per time window.
* **Performance targets**: UF1 (unweighted F1) >0.60 on composite evaluation (state-of-art ~0.55–0.65). Prioritize recall over precision — false negatives (missed micro-expressions) are costlier than false positives.
* **Inference**: Requires ≥60 FPS face capture for reliable detection. TCN approach: <10ms per frame on GPU. 3D-CNN approach: ~30ms per 200ms clip on GPU.

### Model 8: Person Re-Identification

* **Architecture**: OSNet (Omni-Scale Network) or ResNet-50 with IBN (Instance-Batch Normalization) backbone. Trained with triplet loss + center loss on person re-ID datasets. Outputs a 512-dim L2-normalized appearance embedding per person crop.
* **Training data**: Market-1501 (1,501 identities, 32,668 images), MSMT17 (4,101 identities, 126,441 images). Optional fine-tuning on domain-specific data (office/classroom crops) for improved performance in target environments.
* **Matching**: Cosine similarity between stored embeddings and new detections. Threshold: 0.6 for same-identity match (tunable per environment). Gallery management: store last 10 embeddings per track, use max-similarity matching.
* **Performance targets**: mAP >80% on Market-1501. Rank-1 accuracy >90%. Cross-camera re-ID in multi-camera setups: mAP >60%.
* **Inference**: ~15ms per person crop on GPU (ResNet-50), ~8ms on GPU (OSNet-small). CPU fallback available at ~50ms per crop.

### Model 9: VLM-Based Zero-Shot Anomaly Detection

* **Architecture**: Vision-Language Model (VLM) such as InternVL, LLaVA, or Qwen-VL operating on sampled keyframes. Receives a text prompt describing normal vs. anomalous behaviors for the deployment context, and outputs a natural-language assessment + anomaly probability.
* **Prompt template**: "You are monitoring a [exam room / office / restricted area]. The following behaviors are normal: [list]. Flag any behavior that deviates from normal, especially: [list of anomalies]. Describe what you see and rate anomaly severity 0–1."
* **Use cases**: (A) Catch-all detector for anomalies not covered by rule-based or trained models. (B) Generate human-readable alert narratives for review. (C) Rapid deployment to new environments without collecting training data.
* **Sampling**: Process 1 keyframe every 2–5 seconds (not every frame — VLMs are too slow for real-time per-frame). Triggered sampling: increase rate when other modules flag elevated anomaly scores.
* **Performance**: Latency 1–3 seconds per frame depending on model size. Not a primary detector — serves as a second-opinion / audit layer. Can run on cloud GPU or quantized (4-bit GPTQ/AWQ) for local deployment.
* **Auditability**: Every VLM assessment is logged with the input frame, prompt, and full text response, creating an auditable trail of AI reasoning.

## Use Cases

### Use Case 1: Online Exam Proctoring

**Scenario**: A university conducts remote exams. Each student's webcam feed is monitored.

**What VisionGuard detects**:

* Phone visible in hand or on desk
* Eyes looking away from screen for extended periods
* Another person entering the frame
* Reading from unauthorized notes/books
* Earbuds or earpieces
* Suspicious hand gestures (passing objects)

**Output**: Per-student anomaly timeline with flagged incidents, severity scores, and frame snapshots. Proctor dashboard shows all students ranked by anomaly count.

**Rules profile**: exam\_strict — lower thresholds, more categories flagged, real-time alerts to proctor.

**Enhanced Capabilities (Modules 10–12, Models 6–9)**:

* **Whisper & Audio Detection (Module 10, Model 6)**: Detects verbal answer-sharing between students using LSTM-based whisper classification on LFBE acoustic features; real-time speech transcription with keyword flagging catches dictation of answers or question numbers; audio anomaly scoring identifies unusual ambient sounds (phone vibrations, earpiece feedback, paper rustling) using spectral subtraction + OpenL3 deep embeddings.
* **Micro-Expression & Stress Analysis (Module 11, Model 7)**: Tracks involuntary facial Action Units (AU12, AU15, AU4) for deception indicators — elevated stress composites during specific questions may flag answer-copying or unauthorized aid; DISC sub-pixel displacement analysis detects micro-movements invisible to standard pose estimation.
* **Person Re-ID & Absence Tracking (Module 12, Model 8)**: Persistent student identity across camera switches using OSNet/ResNet-50 appearance features; seat assignment mapping tracks bathroom breaks and return times; flags students who swap seats or leave the frame for extended periods.
* **VLM Zero-Shot Contextual (Model 9)**: Text-prompt anomaly detection ('student looking at another student's screen', 'student holding phone under desk') without retraining; generates auditable plain-language alert narratives for exam review boards.
* **Fatigue & Attention Metrics**: PERCLOS eye-closure tracking and EAR/MAR ratios detect drowsiness or distraction patterns; VFOA classification flags sustained off-screen gaze.
* **Multi-Modal Fusion**: Late-fusion scoring combines video pose + audio whisper + gaze direction signals; cross-modal confirmation reduces false positives (e.g., cough vs. whispering distinguished by lip movement + audio correlation).

### Use Case 2: Workplace Productivity Monitoring

**Scenario**: A remote team lead wants aggregated focus metrics (not individual surveillance).

**What VisionGuard tracks**:

* Time spent in focused\_work vs. idle vs. phone\_use vs. absent
* Distraction frequency (how often focus breaks per hour)
* Posture trends (sustained slouching alerts for ergonomics)

**Output**: Daily/weekly summary report per person or team. Activity breakdown pie charts, focus trend lines, distraction heat maps by time-of-day.

**Rules profile**: workspace\_balanced — higher thresholds, focus on time breakdowns rather than individual incidents.

**Enhanced Capabilities (Modules 10–12, Models 6–9)**:

* **Audio Event Classification (Module 10, Model 6)**: Classifies ambient audio into categories (conversation, phone ring, music, silence) to track non-productive audio environments; flags prolonged phone calls vs. brief notifications; audio anomaly scoring detects unusual workplace sounds.
* **Fatigue & Attention Metrics (Model 7 augmented)**: PERCLOS eye-closure percentage tracks drowsiness through the workday; EAR (Eye Aspect Ratio) and MAR (Mouth Aspect Ratio) detect yawning and fatigue onset; attention quality score combines gaze stability + blink rate + posture erect ratio into a 0–100 metric.
* **Person Re-ID & Absence Tracking (Module 12, Model 8)**: Tracks employee desk presence across camera views; calculates precise time-at-desk vs. away percentages; cross-camera handoff maintains identity when employees move between monitored zones (kitchen, meeting rooms, desk).
* **Body Language & Gesture Analysis**: MA-52 micro-action taxonomy detects fidgeting frequency, posture stability index, and restlessness — correlated with engagement levels; iMiGUE-style identity-free gesture analysis ensures privacy-preserving behavioral metrics.
* **VLM Contextual Understanding (Model 9)**: Zero-shot detection of context-dependent behaviors ('employee sleeping at desk', 'employee on personal video call during work hours') with auditable narrative explanations for HR review.
* **Multi-Modal Fusion**: Combines video activity classification + audio environment + screen activity signals; temporal smoothing with 30-second windows prevents alert fatigue from momentary distractions; hierarchical alert levels (info → warning → critical) based on duration and severity.

### Use Case 3: Self-Monitoring for Students

**Scenario**: A student uses VisionGuard on their own to track study habits.

**What VisionGuard tracks**:

* How much of a 2-hour session was actually focused study
* When and how often they checked their phone
* Comparison across sessions (improving or declining focus)

**Output**: Personal dashboard with session-over-session trends, "focus score" gamification, and self-set goals.

**Rules profile**: self\_track — no alerts, focus on time breakdowns and trends. Phone detection without severity scoring.

**Enhanced Capabilities (Modules 10–12, Models 6–9)**:

* **Fatigue & Drowsiness Detection**: PERCLOS (percentage of eye closure time) tracks fatigue onset during long study sessions; EAR/MAR ratios detect yawning and micro-sleep episodes; triggers friendly 'take a break' notifications when attention quality score drops below configurable thresholds.
* **Phone Usage Duration Tracking (Module 10 augmented)**: BYTETracker-based persistent person ID tracks per-session phone usage duration with minute-level granularity; FPI-Det-style classification distinguishes calling vs. texting vs. browsing for detailed phone usage timelines; session-over-session comparison shows improvement trends.
* **Attention Quality Score**: Composite metric (0–100) combining gaze stability, blink rate, posture consistency, and phone-free duration; VFOA (Visual Focus of Attention) classification tracks percentage of time focused on study materials vs. off-screen.
* **Body Language Feedback**: Posture stability index encourages ergonomic study habits; fidgeting frequency tracker provides awareness of restlessness patterns.
* **Gamification Integration**: Attention metrics feed into streak counters, personal bests, and study session ratings; micro-expression valence tracking (optional) shows emotional engagement with study material over time.

### Use Case 4: Security / Restricted Area Monitoring

**Scenario**: A lab or server room has a camera monitoring authorized personnel.

**What VisionGuard detects**:

* Unauthorized person (no recognized face or badge)
* Unusual behavior patterns (loitering, repeated entry/exit)
* Objects being removed (carrying items out that weren't brought in)
* After-hours presence

**Output**: Real-time alerts to security desk via webhook. Event log with timestamps and frame captures.

**Rules profile**: security\_strict — immediate alerts on unknown person, object removal, or after-hours activity.

**Enhanced Capabilities (Modules 10–12, Models 6–9)**:

* **Person Re-ID & Cross-Camera Tracking (Module 12, Model 8)**: OSNet/ResNet-50 appearance-based re-identification tracks individuals across multiple camera views without requiring facial recognition; cross-camera handoff maintains persistent identity as subjects move between zones (hallways, server rooms, restricted labs); unauthorized person detection triggers immediate alerts when unrecognized appearance vectors enter restricted areas.
* **Audio Anomaly Detection (Module 10, Model 6)**: Spectral subtraction + adaptive filtering detects unusual sounds (glass breaking, forced entry, equipment alarms, unauthorized machinery operation); MFCC + OpenL3 deep embeddings classify ambient audio for environmental anomaly scoring; after-hours audio monitoring flags any human activity sounds during scheduled empty periods.
* **VLM Contextual Understanding (Model 9)**: Zero-shot detection of complex scenarios ('person removing equipment from server rack', 'individual accessing filing cabinet after hours', 'tailgating through secured door') without retraining; temporal + spatial context evaluation distinguishes authorized maintenance from suspicious activity; generates auditable plain-language incident narratives for security logs.
* **Object Persistence & Hand-Off Detection**: Tracks objects entering and leaving the frame; flags items removed from restricted areas or left unattended; detects hand-off events between individuals.
* **Multi-Modal Fusion**: Combines video motion detection + audio anomaly + access control signals; cross-modal confirmation (e.g., motion detected + no badge swipe = unauthorized entry) for high-confidence alerting; hierarchical escalation from info → warning → critical → emergency with configurable response actions (webhook, SMS, alarm trigger).

### Use Case 5: Call Center Quality Monitoring

**Scenario**: A call center manager monitors agent behavior during calls.

**What VisionGuard tracks**:

* Agent posture and engagement (leaning in vs. disengaged)
* Phone use during calls
* Time away from desk between calls
* Multi-tasking (looking at other screens during calls)

**Output**: Per-agent daily metrics, team leaderboards, and trend reports for performance reviews.

**Rules profile**: call\_center — moderate thresholds, emphasis on engagement time ratios.

**Enhanced Capabilities (Modules 10–12, Models 6–9)**:

* **Speech Transcription & Keyword Flagging (Module 10, Model 6)**: Real-time transcription of agent speech during calls with configurable keyword/phrase detection (compliance terms, escalation triggers, prohibited language); whisper detection identifies off-mic side conversations or coaching that may violate call center policies; sentiment trajectory analysis tracks emotional tone shifts throughout each call.
* **Micro-Expression & Emotion Analysis (Module 11, Model 7)**: Facial Action Unit tracking detects agent frustration, disengagement, or stress during difficult calls; stress composite score (AU4 brow lowerer + AU15 lip corner depressor + AU23 lip tightener) flags agents who may need supervisor support or a break; deception indicators detect potential policy violations during customer interactions.
* **Fatigue & Attention Metrics**: PERCLOS and EAR tracking detect agent drowsiness during long shifts; MAR (Mouth Aspect Ratio) identifies excessive yawning; attention quality score ensures agents maintain visual focus on their screens and reference materials during calls; VFOA classification flags agents looking away from their workstation for extended periods.
* **Person Re-ID & Desk Tracking (Module 12, Model 8)**: Tracks agent desk presence for accurate time-on-phone vs. break-time ratios; persistent identity ensures metrics are attributed to the correct agent across shift changes and desk swaps.
* **Multi-Modal Fusion**: Combines video engagement metrics + audio sentiment + call duration signals for comprehensive agent performance scoring; temporal smoothing prevents single difficult calls from skewing daily performance ratings; cross-modal confirmation (e.g., disengaged posture + negative audio sentiment = flagged for review).

## API Design

All endpoints are under /api/v1/. Auth via Bearer JWT token in Authorization header.

### Authentication

| Method | Endpoint | Description |
| --- | --- | --- |
| POST | /auth/register | Create new user account |
| POST | /auth/login | Get JWT access + refresh tokens |
| POST | /auth/refresh | Refresh expired access token |
| GET | /auth/me | Get current user profile |

### Sessions

| Method | Endpoint | Description |
| --- | --- | --- |
| POST | /sessions | Create a new monitoring session |
| GET | /sessions | List sessions (paginated, filterable by date/status) |
| GET | /sessions/{id} | Get session details + summary stats |
| PATCH | /sessions/{id} | Update session (stop, add notes) |
| DELETE | /sessions/{id} | Delete session and associated data |
| GET | /sessions/{id}/timeline | Get second-by-second activity timeline |
| GET | /sessions/{id}/report | Get generated summary report |

### Events

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | /sessions/{id}/events | List events for a session (filterable by type/severity) |
| GET | /events/{event\_id} | Get single event detail + frame snapshot URL |

### Analytics

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | /analytics/summary | Aggregate stats across sessions (date range, user) |
| GET | /analytics/activity-breakdown | Time percentage per activity label |
| GET | /analytics/anomaly-trend | Anomaly count/severity over time |
| GET | /analytics/compare | Compare metrics across sessions or users |

### Configuration

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | /config/rules | Get current anomaly rules profile |
| PUT | /config/rules | Update anomaly rules (thresholds, enabled flags) |
| GET | /config/profiles | List available rule profiles (exam, workspace, etc.) |
| POST | /config/profiles | Create a custom rules profile |

### WebSocket

| Endpoint | Description |
| --- | --- |
| ws://host/ws/session/{id} | Live event stream for a session. Sends JSON messages: {"type": "activity", "label": "...", "confidence": 0.9, "timestamp": "..."} or {"type": "anomaly", "severity": 0.8, "flags": [...], "timestamp": "..."} |

### Webhooks

| Method | Endpoint | Description |
| --- | --- | --- |
| POST | /webhooks | Register a webhook URL for event notifications |
| GET | /webhooks | List registered webhooks |
| DELETE | /webhooks/{id} | Remove a webhook |

### Example request/response

**Create session**:

POST /api/v1/sessions
{
 "source\_type": "webcam",
 "source\_id": "0",
 "rules\_profile": "exam\_strict",
 "target\_fps": 5,
 "metadata": {
 "exam\_name": "CS301 Midterm",
 "student\_id": "stu\_12345"
 }
}

Response 201:
{
 "id": "sess\_abc123",
 "status": "active",
 "started\_at": "2026-12-03T10:00:00Z",
 "rules\_profile": "exam\_strict",
 "websocket\_url": "ws://host/ws/session/sess\_abc123"
}

## Database Schema

PostgreSQL 16 with JSONB for flexible metadata. Managed via SQLAlchemy 2.0 + Alembic migrations.

### Tables

**users**

id UUID PRIMARY KEY DEFAULT gen\_random\_uuid()
username VARCHAR(100) UNIQUE NOT NULL
email VARCHAR(255) UNIQUE NOT NULL
password\_hash VARCHAR(255) NOT NULL
role VARCHAR(20) DEFAULT 'viewer' -- admin, monitor, viewer
created\_at TIMESTAMPTZ DEFAULT now()
updated\_at TIMESTAMPTZ DEFAULT now()

**sessions**

id UUID PRIMARY KEY DEFAULT gen\_random\_uuid()
user\_id UUID REFERENCES users(id) ON DELETE CASCADE
source\_type VARCHAR(20) NOT NULL -- webcam, rtsp, file
source\_id VARCHAR(255)
rules\_profile VARCHAR(50) DEFAULT 'default'
target\_fps INTEGER DEFAULT 5
status VARCHAR(20) DEFAULT 'active' -- active, completed, error
started\_at TIMESTAMPTZ DEFAULT now()
ended\_at TIMESTAMPTZ
total\_frames INTEGER DEFAULT 0
metadata JSONB DEFAULT '{}'

**activity\_logs**

id UUID PRIMARY KEY DEFAULT gen\_random\_uuid()
session\_id UUID REFERENCES sessions(id) ON DELETE CASCADE
timestamp TIMESTAMPTZ NOT NULL
activity\_label VARCHAR(30) NOT NULL -- focused\_work, idle, phone\_use, etc.
confidence FLOAT NOT NULL
feature\_vector JSONB -- compressed pose+gaze+object features
frame\_number INTEGER

**anomaly\_events**

id UUID PRIMARY KEY DEFAULT gen\_random\_uuid()
session\_id UUID REFERENCES sessions(id) ON DELETE CASCADE
timestamp TIMESTAMPTZ NOT NULL
severity\_score FLOAT NOT NULL -- 0.0 to 1.0
severity\_level VARCHAR(10) NOT NULL -- low, medium, high
flags TEXT[] NOT NULL -- array of triggered rule names
rule\_score FLOAT
deviation\_score FLOAT
snapshot\_path VARCHAR(500) -- path to saved frame (if enabled)
metadata JSONB DEFAULT '{}'

**session\_summaries**

id UUID PRIMARY KEY DEFAULT gen\_random\_uuid()
session\_id UUID UNIQUE REFERENCES sessions(id) ON DELETE CASCADE
total\_duration INTERVAL NOT NULL
activity\_breakdown JSONB NOT NULL -- {"focused\_work": 0.65, "idle": 0.15, ...}
anomaly\_count INTEGER DEFAULT 0
max\_severity FLOAT DEFAULT 0.0
avg\_severity FLOAT DEFAULT 0.0
focus\_score FLOAT -- derived metric (0-100)
generated\_at TIMESTAMPTZ DEFAULT now()

**rules\_profiles**

id UUID PRIMARY KEY DEFAULT gen\_random\_uuid()
name VARCHAR(50) UNIQUE NOT NULL
description TEXT
rules JSONB NOT NULL -- array of {condition, severity, enabled}
created\_by UUID REFERENCES users(id)
created\_at TIMESTAMPTZ DEFAULT now()

**webhooks**

id UUID PRIMARY KEY DEFAULT gen\_random\_uuid()
user\_id UUID REFERENCES users(id) ON DELETE CASCADE
url VARCHAR(500) NOT NULL
event\_types TEXT[] DEFAULT '{anomaly}' -- which events trigger this webhook
is\_active BOOLEAN DEFAULT true
created\_at TIMESTAMPTZ DEFAULT now()

### Indexes

CREATE INDEX idx\_activity\_session\_time ON activity\_logs(session\_id, timestamp);
CREATE INDEX idx\_anomaly\_session\_severity ON anomaly\_events(session\_id, severity\_level);
CREATE INDEX idx\_sessions\_user\_status ON sessions(user\_id, status);
CREATE INDEX idx\_sessions\_started ON sessions(started\_at DESC);

## Frontend Dashboard

React 18 + TypeScript SPA, built with Vite, styled with Tailwind CSS + shadcn/ui components.

### Pages & views

**1. Live Monitoring** (/monitor)

* Video feed with real-time overlay: pose skeleton lines, gaze direction arrow, object bounding boxes
* Current activity label badge (color-coded: green = focused, yellow = idle, red = anomaly)
* Anomaly severity gauge (0–100 scale, updates every second)
* Alert ticker: scrolling list of recent anomaly events with timestamps
* Multi-camera grid view for proctoring scenarios (2×2, 3×3 layouts)

**2. Session Detail** (/sessions/:id)

* Activity timeline: horizontal stacked bar showing second-by-second activity labels (color-coded blocks)
* Anomaly markers: red pins on the timeline you can click to jump to that moment
* Summary stats cards: total duration, focus percentage, anomaly count, max severity
* Event table: sortable list of all events with type, severity, timestamp, and snapshot thumbnail
* Video scrubber (for recorded sessions): seek to any point and see the ML overlay

**3. Analytics** (/analytics)

* Date range picker + user/session filters
* Activity breakdown pie chart (time % per activity label)
* Focus trend line chart (focus score over days/weeks)
* Anomaly frequency bar chart (count per day, stacked by severity)
* Heatmap: distraction frequency by hour-of-day and day-of-week
* Comparison mode: side-by-side metrics for two sessions or two users

**4. Session History** (/sessions)

* Paginated table of past sessions
* Columns: date, duration, focus score, anomaly count, status
* Quick filters: date range, status (completed/active/error), minimum anomaly count
* Search by metadata (exam name, student ID)

**5. Settings** (/settings)

* Rules profile editor: toggle rules on/off, adjust thresholds with sliders
* Webhook management: add/remove/test webhook URLs
* Camera configuration: select source, set target FPS
* User management (admin only): invite users, assign roles
* Data retention settings: auto-delete after N days, frame snapshot toggle

### Real-time architecture

* WebSocket connection via Socket.IO client, auto-reconnect with exponential backoff
* State management: Zustand for global state, React Query for API data with cache invalidation
* Video feed: <video> element with MediaStream API for webcam, or HLS.js for RTSP relay
* Canvas overlay: <canvas> layer on top of video for drawing pose skeletons and boxes
* Target: <200ms from event occurrence to dashboard update

## Project Structure

visionguard/
├── README.md
├── LICENSE
├── pyproject.toml # Python project config (uv/pip)
├── docker-compose.yml # PostgreSQL, Redis, backend, frontend
├── Dockerfile.backend
├── Dockerfile.frontend
├── .env.example
├── .github/
│ └── workflows/
│ ├── ci.yml # Lint + test on PR
│ └── docker-build.yml # Build & push images on merge
│
├── backend/
│ ├── \_\_init\_\_.py
│ ├── main.py # FastAPI app entrypoint
│ ├── config.py # Settings (Pydantic BaseSettings)
│ ├── dependencies.py # Dependency injection (DB, Redis)
│ │
│ ├── capture/
│ │ ├── \_\_init\_\_.py
│ │ ├── source.py # VideoSource (webcam, RTSP, file)
│ │ ├── sampler.py # Frame sampling & normalization
│ │ └── buffer.py # Circular frame buffer
│ │
│ ├── pose/
│ │ ├── \_\_init\_\_.py
│ │ ├── mediapipe\_pose.py # MediaPipe BlazePose wrapper
│ │ ├── yolo\_pose.py # YOLO-Pose fallback
│ │ └── features.py # Derived pose features
│ │
│ ├── gaze/
│ │ ├── \_\_init\_\_.py
│ │ ├── face\_mesh.py # MediaPipe Face Mesh
│ │ ├── iris.py # Iris landmark tracking
│ │ └── estimator.py # Head pose + gaze direction
│ │
│ ├── objects/
│ │ ├── \_\_init\_\_.py
│ │ ├── detector.py # YOLOv8 object detection
│ │ ├── tracker.py # ByteTrack integration
│ │ └── classes.py # Target class definitions
│ │
│ ├── activity/
│ │ ├── \_\_init\_\_.py
│ │ ├── fusion.py # Feature vector fusion
│ │ ├── classifier.py # TSM / SlowFast classifier
│ │ └── labels.py # Activity label definitions
│ │
│ ├── anomaly/
│ │ ├── \_\_init\_\_.py
│ │ ├── rules.py # Rule engine (configurable)
│ │ ├── baseline.py # Gaussian baseline deviation
│ │ └── scorer.py # Combined anomaly scorer
│ │
│ ├── events/
│ │ ├── \_\_init\_\_.py
│ │ ├── bus.py # Async event bus
│ │ ├── types.py # Event type definitions
│ │ └── handlers.py # DB writer, WS broadcaster, webhook
│ │
│ ├── api/
│ │ ├── \_\_init\_\_.py
│ │ ├── routes/
│ │ │ ├── auth.py
│ │ │ ├── sessions.py
│ │ │ ├── events.py
│ │ │ ├── analytics.py
│ │ │ ├── config.py
│ │ │ └── webhooks.py
│ │ ├── websocket.py # WebSocket endpoint
│ │ ├── schemas.py # Pydantic request/response models
│ │ └── auth.py # JWT authentication logic
│ │
│ ├── db/
│ │ ├── \_\_init\_\_.py
│ │ ├── models.py # SQLAlchemy ORM models
│ │ ├── session.py # Async DB session factory
│ │ └── migrations/ # Alembic migrations
│ │ ├── env.py
│ │ └── versions/
│ │
│ └── pipeline/
│ ├── \_\_init\_\_.py
│ ├── runner.py # Main pipeline orchestrator
│ └── worker.py # Celery background tasks
│
├── frontend/
│ ├── package.json
│ ├── tsconfig.json
│ ├── vite.config.ts
│ ├── tailwind.config.ts
│ ├── index.html
│ └── src/
│ ├── main.tsx
│ ├── App.tsx
│ ├── api/ # API client (axios + React Query)
│ ├── components/ # Shared UI components
│ ├── pages/
│ │ ├── Monitor.tsx
│ │ ├── SessionDetail.tsx
│ │ ├── Analytics.tsx
│ │ ├── SessionHistory.tsx
│ │ └── Settings.tsx
│ ├── hooks/ # Custom hooks (useWebSocket, useSession)
│ ├── store/ # Zustand stores
│ ├── types/ # TypeScript type definitions
│ └── utils/ # Helpers (formatters, constants)
│
├── models/ # Trained model weights (.pt, .onnx)
│ ├── yolov8n-custom.pt
│ └── tsm-activity.pt
│
├── data/
│ ├── rules/ # JSON rule profile configs
│ │ ├── exam\_strict.json
│ │ ├── workspace\_balanced.json
│ │ └── self\_track.json
│ └── sample\_videos/ # Test videos for development
│
├── tests/
│ ├── conftest.py
│ ├── test\_capture/
│ ├── test\_pose/
│ ├── test\_gaze/
│ ├── test\_objects/
│ ├── test\_activity/
│ ├── test\_anomaly/
│ ├── test\_api/
│ └── test\_pipeline/
│
├── scripts/
│ ├── seed\_db.py # Seed database with test data
│ ├── train\_object\_detector.py # Fine-tune YOLOv8
│ ├── train\_activity\_model.py # Train TSM classifier
│ ├── collect\_training\_data.py # Record + label training sessions
│ └── benchmark\_pipeline.py # Measure FPS / latency
│
└── docs/
 ├── mkdocs.yml
 └── docs/
 ├── index.md
 ├── architecture.md
 ├── api-reference.md
 └── deployment.md

## Implementation Roadmap

### Phase 1: Foundation (Weeks 1–2)

**Goal**: Project scaffolding, video capture, and basic pose detection working end-to-end.

* ☐ Initialize repo with pyproject.toml, Docker Compose (Postgres + Redis), CI workflow
* ☐ Implement capture module: webcam source, frame sampler, circular buffer
* ☐ Integrate MediaPipe Pose: frame in → 33 keypoints out
* ☐ Build minimal FastAPI server with health check and session CRUD
* ☐ Set up SQLAlchemy models + Alembic migrations for users, sessions
* ☐ Write unit tests for capture and pose modules

**Deliverable**: Run a script that opens your webcam, draws pose landmarks on screen, and stores session metadata in Postgres.

### Phase 2: Detection Suite (Weeks 3–4)

**Goal**: Add gaze tracking and object detection; all three feature extraction branches running in parallel.

* ☐ Implement gaze module: Face Mesh, head pose, iris tracking
* ☐ Implement objects module: YOLOv8 inference, ByteTrack
* ☐ Collect and annotate initial training data for custom object classes (~500 images)
* ☐ Fine-tune YOLOv8-nano on custom classes
* ☐ Implement fusion module: combine pose + gaze + objects into single feature vector
* ☐ Parallel execution: asyncio tasks for concurrent branch processing
* ☐ Tests for each detection module + fusion

**Deliverable**: Pipeline that processes live webcam feed and outputs fused feature vectors at 5 FPS.

### Phase 3: Classification & Scoring (Weeks 5–6)

**Goal**: Activity classification and anomaly scoring producing real events.

* ☐ Record labeled training sessions (self + 2–3 volunteers, 10+ hours)
* ☐ Train TSM activity classifier (transfer from Kinetics-400)
* ☐ Implement anomaly module: rule engine + baseline deviation scorer
* ☐ Create rule profiles (exam\_strict, workspace\_balanced, self\_track)
* ☐ Implement events module: async event bus with DB writer
* ☐ Add activity\_logs and anomaly\_events DB tables + migrations
* ☐ Evaluation: measure precision/recall on held-out test sessions

**Deliverable**: Full pipeline from webcam to scored events stored in Postgres, with printed console alerts.

### Phase 4: API & Real-time (Weeks 7–8)

**Goal**: Complete REST API and WebSocket streaming.

* ☐ Implement all API routes (auth, sessions, events, analytics, config, webhooks)
* ☐ JWT authentication with role-based access
* ☐ WebSocket endpoint for live event streaming
* ☐ Webhook dispatcher (HTTP POST on anomaly events)
* ☐ Pydantic schemas for all request/response models
* ☐ API integration tests with pytest + httpx
* ☐ Auto-generated OpenAPI docs

**Deliverable**: Working API that a frontend can connect to; test with Postman/curl.

### Phase 5: Dashboard (Weeks 9–11)

**Goal**: React frontend with live monitoring and analytics.

* ☐ Scaffold React + TypeScript + Vite project with Tailwind + shadcn/ui
* ☐ Build Live Monitoring page: video feed + overlay canvas + alert ticker
* ☐ Build Session Detail page: activity timeline + event table + summary cards
* ☐ Build Analytics page: activity breakdown chart, focus trend, anomaly frequency
* ☐ Build Session History page: paginated table with filters
* ☐ Build Settings page: rules editor, webhook config, camera setup
* ☐ WebSocket integration: real-time event updates on Monitor page
* ☐ Responsive design for tablet/desktop

**Deliverable**: Fully functional dashboard connected to live backend.

### Phase 6: Polish & Deploy (Weeks 12–14)

**Goal**: Production readiness, performance optimization, documentation.

* ☐ Performance profiling and optimization (target: <100ms per frame)
* ☐ GPU acceleration for inference (CUDA / ONNX Runtime)
* ☐ Collect more training data (target: 50+ hours labeled) and retrain
* ☐ Error handling and graceful degradation (camera disconnect, model failure)
* ☐ Comprehensive testing (unit, integration, end-to-end)
* ☐ Docker Compose production config with health checks
* ☐ MkDocs documentation: architecture, API reference, deployment guide
* ☐ Record demo video showing all use cases
* ☐ README with setup instructions, screenshots, and feature overview

**Deliverable**: Deployable application with documentation and demo.

## Development Setup

### Prerequisites

* Python 3.11+
* Node.js 20+ and npm
* Docker and Docker Compose
* A webcam (for live testing)
* GPU recommended (NVIDIA with CUDA 12+) but CPU works for development

### Quick start

# 1. Clone the repo
git clone https://github.com/PHANI465/visionguard.git
cd visionguard

# 2. Copy environment config
cp .env.example .env
# Edit .env with your Postgres password, Redis URL, JWT secret

# 3. Start infrastructure (Postgres + Redis)
docker compose up -d postgres redis

# 4. Set up Python backend
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 5. Run database migrations
alembic upgrade head

# 6. Seed test data (optional)
python scripts/seed\_db.py

# 7. Start the backend server
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000

# 8. Set up and start the frontend (new terminal)
cd frontend
npm install
npm run dev
# Frontend runs on http://localhost:5173

### Docker (full stack)

# Build and start everything
docker compose up --build

# Backend: http://localhost:8000
# Frontend: http://localhost:5173
# API docs: http://localhost:8000/docs

### Environment variables

# Database
DATABASE\_URL=postgresql+asyncpg://visionguard:password@localhost:5432/visionguard

# Redis
REDIS\_URL=redis://localhost:6379/0

# Auth
JWT\_SECRET=your-secret-key-change-in-production
JWT\_ALGORITHM=HS256
ACCESS\_TOKEN\_EXPIRE\_MINUTES=30

# Pipeline
TARGET\_FPS=5
ANOMALY\_THRESHOLD\_LOW=0.3
ANOMALY\_THRESHOLD\_MEDIUM=0.6
ANOMALY\_THRESHOLD\_HIGH=0.8
BASELINE\_WINDOW\_SECONDS=60

# Optional
SAVE\_FLAGGED\_FRAMES=false
WEBHOOK\_TIMEOUT\_SECONDS=5
LOG\_LEVEL=INFO

### Running tests

# Backend tests
pytest tests/ -v --cov=backend

# Frontend tests
cd frontend && npm test

# Lint
ruff check backend/
mypy backend/
cd frontend && npm run lint

### Training custom models

# 1. Collect training data (records labeled webcam sessions)
python scripts/collect\_training\_data.py --duration 300 --output data/training/

# 2. Fine-tune YOLOv8 on custom object classes
python scripts/train\_object\_detector.py \
 --data data/training/objects/ \
 --epochs 100 \
 --model yolov8n.pt \
 --output models/yolov8n-custom.pt

# 3. Train activity classifier
python scripts/train\_activity\_model.py \
 --data data/training/activities/ \
 --backbone tsm\_resnet18 \
 --epochs 50 \
 --output models/tsm-activity.pt

# 4. Benchmark pipeline performance
python scripts/benchmark\_pipeline.py --source 0 --duration 60

### IDE setup (VS Code + Claude / Cursor)

Recommended extensions:

* Python + Pylance
* Ruff
* ESLint + Prettier
* Tailwind CSS IntelliSense
* Docker
* Thunder Client (API testing)

Recommended workspace settings:

{
 "python.defaultInterpreterPath": ".venv/bin/python",
 "python.analysis.typeCheckingMode": "basic",
 "editor.formatOnSave": true,
 "[python]": {
 "editor.defaultFormatter": "charliermarsh.ruff"
 }
}

For Claude Code / Cursor, start with:

"Implement the capture module following the outline in the VisionGuard project doc. Start with backend/capture/source.py — webcam capture using OpenCV VideoCapture, configurable FPS, and graceful error handling."

## Advanced Detection Methods Catalog

This section catalogs all detection methods identified through comprehensive research, organized by detection category. Each method is mapped to the core module and ML model that implements it, with references to relevant datasets and benchmarks.

### Detection Category 1: Phone Usage Analysis

Goes beyond simple phone object detection to track how, when, and how long each person uses their phone.

* **Phone presence duration tracking**: ByteTrack assigns persistent person IDs; when a phone bounding box overlaps a person's bounding box, a per-person phone-usage timer accumulates. Reports total phone time, number of phone-check episodes, and average episode duration per person per session.
* **Face-Phone Interaction (FPI) analysis**: Classifies the type of phone interaction — calling (phone near ear), texting (phone in hand, head tilted down), browsing (phone held at mid-level, eyes on screen), or idle holding. Based on spatial relationship between phone bounding box, hand keypoints, face orientation, and gaze direction. Inspired by FPI-Det dataset methodology.
* **Phone usage timeline**: Per-person timeline showing every phone pickup/putdown event with timestamps, enabling supervisors to see exact patterns (e.g., checks phone every 15 minutes for 30 seconds vs. one continuous 10-minute call).
* **Module**: Object Detection (phone bbox) + Pose Estimation (hand keypoints) + Gaze Tracking (gaze direction) + Re-ID (persistent person ID)
* **Model**: YOLOv8 + ByteTrack + rule-based FPI classifier

### Detection Category 2: Audio-Based Anomaly Detection

Captures behaviors that are invisible to cameras: whispering answers, unauthorized phone calls, verbal collusion.

* **Whisper detection**: LSTM on LFBE features distinguishes whispered speech from normal speech, background noise, and silence. Critical for exam proctoring where visual-only systems miss verbal answer-sharing between adjacent test-takers.
* **Real-time speech transcription + keyword flagging**: Whisper/Vosk transcribes audio in real-time. Configurable keyword lists per use case (exam: question numbers, subject terms; workplace: competitor names, confidential project names). Flags when continuous speech exceeds a duration threshold.
* **Audio event classification**: YAMNet/PANNs classify environmental sounds — phone ringing, door open/close, paper rustling, typing, coughing, laughter. Provides context to visual detections (e.g., paper rustling + hand movement toward pocket = possible cheat sheet).
* **Audio anomaly scoring**: One-class SVM on OpenL3 embeddings detects sounds that deviate from the learned baseline of "normal" environmental audio. No pre-defined event categories needed — catches unexpected sounds.
* **Module**: Audio Analysis
* **Model**: LSTM whisper classifier + OpenL3 + One-class SVM + YAMNet

### Detection Category 3: Micro-Expression & Stress Detection

Detects involuntary physiological responses that indicate stress, deception, or emotional arousal.

* **Facial micro-expression recognition**: Detects the 7 universal micro-expressions (happiness, sadness, surprise, fear, anger, disgust, contempt) from rapid involuntary facial muscle movements lasting 40–200ms. Requires high frame rate (≥60 FPS) face capture.
* **Facial Action Unit (AU) tracking**: Continuous monitoring of AU activations (AU1: inner brow raise, AU4: brow lowerer, AU12: lip corner puller, etc.) to detect stress patterns. Sustained AU4+AU7 (brow lowerer + lid tightener) correlates with cognitive load and deception.
* **Digital Image Speckle Correlation (DISC)**: Sub-pixel displacement analysis on face crops detects micro-movements invisible to conventional frame differencing. Research-grade sensitivity for high-stakes proctoring.
* **Stress composite score**: Combines micro-expression frequency, AU activation patterns, blink rate changes (from EAR — Eye Aspect Ratio), and mouth movements (MAR — Mouth Aspect Ratio) into a single 0–1 stress indicator per person.
* **Module**: Micro-Expression & Micro-Gesture Analysis
* **Model**: TCN on landmark displacements or 3D-CNN on face ROI clips

### Detection Category 4: Fatigue & Attention Metrics

Quantifies attention quality and fatigue levels using established psychophysiological measures.

* **PERCLOS (Percentage of Eye Closure Time)**: Measures the percentage of time the eyes are closed over a rolling window (typically 1–3 minutes). PERCLOS > 80% over 1 minute indicates drowsiness. Computed from Eye Aspect Ratio (EAR) derived from the Face Mesh eye landmarks.
* **Eye Aspect Ratio (EAR)**: Ratio of vertical to horizontal eye dimensions from 6 eye landmarks. EAR < 0.2 sustained > 300ms = blink; blink rate >25/min or <10/min flags fatigue or intense focus. Adapted from driver monitoring systems.
* **Mouth Aspect Ratio (MAR)**: Analogous to EAR but for yawning detection. MAR > threshold sustained > 1 second = yawn event. Yawn frequency tracked per person per session.
* **Visual Focus of Attention (VFOA)**: Classifies where the person is looking into discrete categories: screen/document, another person, phone, window/door, other. Reports percentage of time in each VFOA category per person per session.
* **Attention quality score**: Composite metric combining gaze-on-target percentage, PERCLOS inverse, blink regularity, and head stability into a single 0–100 attention score per person per time window.
* **Module**: Gaze Tracking + Pose Estimation
* **Model**: Rule-based computation from Face Mesh landmarks

### Detection Category 5: Person Re-Identification & Absence Tracking

Maintains persistent identity across occlusions and re-entries for accurate per-person time tracking.

* **Appearance-based re-identification**: OSNet/ResNet-50 extracts 512-dim appearance embeddings per person. When a track is lost (person leaves frame), embeddings are stored. On re-detection, cosine similarity matching re-links the person to their original ID.
* **Seat assignment & departure detection**: Each person is mapped to a seat/station based on initial position. The system detects when a person leaves their assigned area (bounding box disappears from region for > T seconds) and when they return. Logs per-person absence timeline.
* **Cross-camera person handoff**: For multi-camera deployments, matches person embeddings across camera views using Hungarian algorithm with appearance + spatial constraints. Maintains single identity across all views.
* **Bathroom/break tracking**: Automatically logs when a person leaves and returns, computing total away-time per session. Configurable thresholds for acceptable vs. flagged absence duration.
* **Module**: Person Re-Identification & Tracking
* **Model**: OSNet / ResNet-50 with triplet + center loss

### Detection Category 6: Body Language & Gesture Analysis

Analyzes full-body micro-gestures and posture patterns for behavioral insights.

* **52-category micro-action recognition**: Based on MA-52 taxonomy, detects micro-actions across 7 body parts: head (nodding, shaking, tilting), face (lip biting, jaw clenching), hands (finger tapping, fist clenching, nail biting), arms (folding, scratching, rubbing), shoulders (shrugging, tensing), legs (bouncing, crossing/uncrossing), feet (tapping, restless movement).
* **Fidgeting frequency & intensity**: Tracks repetitive small movements over time. Rising fidgeting frequency often correlates with anxiety, boredom, or the urge to check a phone. Computed from pose landmark velocity and acceleration.
* **Posture stability scoring**: Measures trunk sway, head bob, and shoulder asymmetry over time. Stable posture correlates with focused work; increasing instability correlates with disengagement.
* **iMiGUE-style identity-free processing**: Gesture patterns are analyzed without linking to biometric identity — only behavioral classification labels are output. Preserves privacy while enabling behavioral analytics.
* **Module**: Micro-Expression & Micro-Gesture Analysis + Pose Estimation
* **Model**: TSM/SlowFast on pose sequences + rule-based posture metrics

### Detection Category 7: VLM-Powered Contextual Understanding

Uses Vision-Language Models as a second-opinion layer for catching edge cases and generating human-readable alerts.

* **Zero-shot anomaly detection**: A VLM receives sampled keyframes + a text prompt describing what is normal/abnormal for this environment. Detects anomalies without any training data for the specific deployment. Useful for rapid deployment to new environments.
* **Contextual scene understanding**: The VLM evaluates temporal + spatial context together — e.g., "a person reaching into their bag" is normal at the start of an exam (getting supplies) but suspicious mid-exam. Rule-based systems miss this temporal context.
* **Auditable plain-language alert narratives**: Every VLM-generated alert includes a natural language explanation of what was observed and why it was flagged. Creates an auditable trail that human reviewers can quickly assess (vs. reviewing raw video).
* **Triggered sampling**: VLM analysis is not run on every frame (too slow/expensive). Instead, it is triggered when other modules flag elevated anomaly scores, analyzing a burst of frames around the flagged event for confirmation.
* **Module**: VLM-Based Zero-Shot Anomaly Detection (runs as an overlay on all other modules)
* **Model**: InternVL / LLaVA / Qwen-VL (quantized 4-bit for local, full-precision for cloud)

### Detection Category 8: Multi-Modal Fusion

Combines signals from all modalities into a unified anomaly assessment.

* **Late fusion scoring**: Each module produces an independent anomaly score (0–1). The fusion layer combines them using a weighted sum with learned or configurable weights per use case. Weights reflect each modality's reliability for the deployment context (e.g., audio weight = 0 if no microphone available).
* **Temporal smoothing**: Raw per-frame scores are smoothed with an exponential moving average (EMA) to reduce flicker. Alert is triggered only when the smoothed score exceeds the threshold for a sustained duration (e.g., > 0.7 for > 3 seconds).
* **Cross-modal confirmation**: High-confidence alerts require corroboration from ≥2 modalities. A phone detection (visual) + speech transcription (audio) is a stronger signal than either alone. Reduces false positives by requiring multi-modal agreement.
* **Hierarchical alert levels**: Green (score < 0.3: normal), Yellow (0.3–0.6: attention), Orange (0.6–0.8: warning, logged), Red (> 0.8: alert, real-time notification). Thresholds configurable per rules profile.
* **Module**: Anomaly Scoring (enhanced)
* **Model**: Weighted fusion + EMA + cross-modal confirmation rules

### Detection Category 9: Advanced Object & Scene Analysis

Extends basic object detection with contextual and temporal awareness.

* **Unauthorized object persistence tracking**: Not just detecting an object (cheat sheet, second phone, earbuds) but tracking how long it has been visible, whether it was concealed and then revealed, and its proximity to the person's hands/face. A phone face-down on a desk is different from a phone being actively used.
* **Object hand-off detection**: Detects when an object (paper, phone) is passed between two people. Requires tracking object-person association over time. Critical for detecting answer-sharing during exams.
* **Screen content analysis (optional)**: For use cases where the person's screen is captured (remote proctoring, workplace monitoring), detect unauthorized applications, browser tabs, or content. Requires screen recording integration.
* **Scene change detection**: Background subtraction to detect environmental changes — new objects appearing on the desk, lighting changes (phone screen glow under desk), or reference materials being placed in view.
* **Module**: Object Detection + Activity Classification
* **Model**: YOLOv8 + ByteTrack + rule-based temporal analysis

### Detection Category 10: Algorithmic Approaches (State of the Art 2026)

Reference catalog of algorithm families available for anomaly detection, with applicability to VisionGuard.

| Algorithm Family | Methods | Best For | AUC Range |
| --- | --- | --- | --- |
| Distance-based | kNN, LOF, Isolation Forest, One-Class SVM | Tabular feature anomalies, audio embeddings | 0.70–0.85 |
| Reconstruction-based | Autoencoder, MemAE, VAE/GAN | Unsupervised video frame anomaly, learning normal patterns | 0.75–0.90 |
| Sequence-based | LSTM, Transformer (TimeSformer, VideoMAE) | Temporal activity sequences, long-range dependencies | 0.80–0.92 |
| CLIP/VLM-based | VadCLIP, TPWNG, TrCLIP-VAD | Zero-shot anomaly detection, text-prompt-defined anomalies | 0.85–0.88 |
| Weakly-supervised MIL | RTFM, MGFN, PEL4VAD | Video-level labeled datasets, surveillance anomaly detection | 0.82–0.90 |

**Recommended VisionGuard stack (4-pillar approach)**:

1. **Edge detection layer**: YOLOv8-nano + ByteTrack for real-time object detection and person tracking
2. **Self-supervised unsupervised layer**: MemAE or VAE for learning environment-specific "normal" patterns without labeled anomaly data
3. **Foundation model reasoning layer**: VLM (InternVL/Qwen-VL) for contextual understanding and plain-language alerting
4. **Integration bridge**: ONVIF Profile M for IP camera interoperability and standardized metadata exchange

## Phased Feature-Recovery Plan

The revised product document narrowed VisionGuard to a single-camera pilot with two profiles (after-hours entry alert, room occupancy). This plan bridges that practical approach with the full research catalog — recovering 14 of 17 original features across four phases, each shipping as a usable product. Every recovered feature meets three tests: peer-reviewed or production-validated accuracy figures exist, an open-source implementation is available, and it can run concurrently on a single GPU within the pilot's latency targets (p95 ≤ 2 s).

### Architectural Backbone: RTMO + Triton

**Replace standalone OpenCV person detector with RTMO (ICLR 2025).** RTMO is a one-stage model that detects every person in the frame and estimates their full-body pose in a single forward pass — 74.8 % AP on COCO val2017 at 141 FPS on a V100 with TensorRT FP16. Person detection (which the pilot already needs) and 17-keypoint pose estimation come at essentially the same compute cost as detection alone. This unlocks pose-dependent features (phone detection, gesture recognition, fatigue posture cues, activity classification) without adding a second model.

**Run all models through NVIDIA Triton Inference Server** for concurrent multi-model scheduling on a single GPU. Research confirms ≤ 3 concurrent models is optimal; above that, a simpler scheduler performs better. The phased plan groups models into shared-backbone bundles that count as one inference call each.

### Phase 1 — Pilot + Quick Wins (Weeks 1–14)

Stays at 5 FPS. Same two profiles, same 14-week roadmap, same pilot thresholds from the revised product document.

| Feature | What Changes | Evidence | Model / Tool |
| --- | --- | --- | --- |
| Person detection + zone rules | Swap OpenCV for RTMO backbone | 74.8 % AP COCO, 141 FPS (V100 TRT FP16) | RTMO-l + TensorRT |
| Phone usage detection | RTMO pose gives hand keypoints; small YOLOv8 classifier on cropped hand region | 92.5–96 % accuracy; validated in manufacturing restricted zones (Frontiers, April 2025) | YOLOv8-nano phone head |
| Person Re-ID (single camera) | Re-identify someone after occlusion or leaving / re-entering frame | OSNet + DeepSORT; single-camera ReID validated with domain generalisation | OSNet + DeepSORT |
| Body pose baseline | RTMO already outputs 17 keypoints — log them | MediaPipe-equivalent landmarks validated real-time on consumer hardware | RTMO (already running) |
| Dwell + trajectory analytics | Use tracked poses over time for dwell duration, movement patterns | ByteTrack / BoT-SORT on GTX 1650 4 GB in real-time surveillance pipeline | ByteTrack |

**GPU requirement.** Single mid-range GPU (RTX 3060 or Jetson Orin NX). RTMO + YOLOv8-nano phone head + OSNet embedding extraction fit within Triton’s 3-model concurrency sweet spot.

**Validation approach.** Phone detection accuracy measured against manually annotated pilot footage. Re-ID accuracy measured by tracking consistency score (percentage of re-entries correctly linked).

### Phase 2 — Frame Rate Upgrade + Facial Features (Weeks 15–24)

Upgrade capture from 5 FPS to 15 FPS. This unlocks facial-feature models while keeping compute manageable.

| Feature | Why 15 FPS Is Enough | Evidence | Model / Tool |
| --- | --- | --- | --- |
| Fatigue detection (PERCLOS / EAR / MAR) | Eye-closure ratio needs ≥ 15 FPS to measure percentage of time eyes are closed | 92–96 % accuracy in commercial fleet systems; validated on webcams with Dlib / MediaPipe; even ESP32 can run EAR + PERCLOS | MediaPipe Face Mesh → PERCLOS / EAR / MAR calculator |
| Gaze direction (VFOA) | Head pose + eye gaze estimation needs temporal smoothing | GazeOnce360 (CVPR 2026): multi-person gaze from single camera | GazeOnce360 or L2CS-Net |
| Engagement scoring | Combines gaze direction + head pose + activity state | 96.67 % accuracy vs. human expert, κ = 0.933 (Frontiers 2026); ground truth via curriculum-aligned instructional design | Composite score from gaze + pose + fatigue signals |

**Word-doc objection addressed.** The revised document cut fatigue / engagement because “5 FPS captures one frame every 200 ms, cannot catch 40 ms facial micro-movements.” This is correct for micro-expressions (which need 25–30+ FPS), but PERCLOS and EAR are slow metrics — they measure percentage of time over a 60-second window. At 15 FPS, 900 frames per PERCLOS window is more than sufficient.

**Ground truth for engagement.** The revised document objected that engagement has “no reliable verification method.” 2026 research provides one: curriculum-aligned ground truth labels derived from intentional instructional design elements. When a known task is on-screen, expected gaze direction and activity state are defined in advance. Deviation = disengagement. Validated at 96.67 % accuracy against human expert annotation.

**GPU requirement.** Same GPU as Phase 1. MediaPipe Face Mesh is lightweight (runs on mobile phones). The 15 FPS upgrade triples frame processing but RTMO at 141 FPS has massive headroom.

**New profile option.** “Alert when occupant shows signs of fatigue” (PERCLOS > threshold for > N seconds). Useful for safety-critical environments (labs, control rooms).

### Phase 3 — Audio + VLM Intelligence Layer (Weeks 25–34)

Adds microphone input from the surveillance camera. Adds a VLM as a secondary reasoning layer on sampled frames, not every frame.

| Feature | How It Works | Evidence | Model / Tool |
| --- | --- | --- | --- |
| Audio anomaly detection | MFCC + OpenL3 embeddings → lightweight classifier | F1 score 96.12 % with teacher–student training on surveillance camera microphones | Spectral subtraction → MFCC + OpenL3 → SVM ensemble |
| Sound event classification | Detect glass breaking, shouting, door slam, silence-in-expected-noise | FAT-Net (MFCC + Transformer) for audio noise anomaly; PANNs for general audio classification | PANNs + lightweight event classifier |
| VLM zero-shot anomaly detection | On flagged frames only, send to VLM with text prompt describing what is anomalous | AnyAnomaly (WACV 2026): 80–92 % AUC-ROC zero-shot; Qwen2.5-VL-3B at 80.56 % accuracy, ~3 s / clip | AnyAnomaly (open-source) or Qwen2.5-VL-3B via vLLM |
| Multi-modal fusion | Late fusion: visual anomaly score + audio anomaly score → combined confidence | Cross-modal confirmation reduces false positives; temporal smoothing prevents flicker | Weighted late fusion with temporal smoothing |

**VLM usage pattern.** The VLM does not run on every frame. It runs on-demand: (1) when the rule-based system flags an anomaly and confidence is below threshold, the VLM provides a second opinion; (2) when setting up a new camera, the customer describes anomalies in natural language (“alert me if someone is carrying boxes out after 6 PM”), and the VLM converts that to detection logic. This keeps GPU cost low — 1–5 clips per hour rather than continuous video.

**GPU requirement.** Audio processing is CPU-bound. VLM inference needs GPU but runs infrequently. RTX 4070 or equivalent handles everything. For on-prem privacy, Qwen2.5-VL-3B fits in 8 GB VRAM.

**New profile options.** “Alert on unusual sounds after hours.” “Alert when visual + audio anomaly scores both exceed threshold” (high-confidence mode with very low false positives).

### Phase 4 — Advanced Behavioural Analysis (Weeks 35–44)

Upgrade to 25–30 FPS for cameras that need facial micro-analysis. Keep 15 FPS as default for cameras that don’t.

| Feature | Requirement | Evidence | Model / Tool |
| --- | --- | --- | --- |
| Gesture / activity classification | Classify pose sequences into activities (typing, reading, talking, idle, away) | MediaPipe + LSTM / Transformer on pose sequences; SocialGesture (CVPR 2025) for multi-person gesture understanding | Pose sequence → Temporal CNN or Transformer classifier |
| Object interaction detection | Detect hand–object interactions (picking up, putting down, using device) | Grounding DINO: open-vocabulary detection via text prompts | Grounding DINO (open-source) |
| Micro-expression detection | Requires 25–30+ FPS minimum; temporal interpolation bridges from 25 to effective 100 FPS | One 2025 study validated at 30 FPS with MediaPipe + action units; Pfister et al. temporal interpolation matches 100 FPS accuracy from 25 FPS | MediaPipe Face Mesh → AU classifier + temporal interpolation |
| Multi-camera handoff | When customer deploys 2+ cameras, track person across views | Person Re-ID (OSNet from Phase 1) + cross-camera appearance matching | OSNet embeddings + Hungarian algorithm matching |

**Micro-expression caveat.** At 5 FPS it is impossible. At 25–30 FPS with temporal interpolation, it becomes feasible but accuracy is lower than purpose-built 200 FPS systems. Positioned as “stress indicator” (elevated facial muscle tension patterns) rather than “deception detection” — the research supports the former but not the latter.

**What stays cut permanently.**

* Full speech transcription (privacy risk, not needed for anomaly detection).
* “Deception detection” branding (no ground truth exists).
* “Productivity score” as a standalone metric (unverifiable — instead, the system reports what happened and lets the customer interpret).

### Shared-Backbone Model Budget

Shared-backbone architectures collapse what looks like 9+ models into 3–4 actual inference calls.

| Inference Slot | Models Sharing It | Output |
| --- | --- | --- |
| Slot 1: RTMO | Person detection + pose estimation (17 keypoints) | Bounding boxes, skeleton, hand positions |
| Slot 2: Face / Gaze head | MediaPipe Face Mesh → PERCLOS, EAR, MAR, gaze, AU classification | Fatigue, attention, micro-expression signals |
| Slot 3: Appearance embeddings | OSNet for Re-ID + YOLOv8-nano for phone classification | Person tracking continuity, phone detection |
| Slot 4 (async): VLM | AnyAnomaly / Qwen2.5-VL on flagged frames only | Zero-shot anomaly reasoning, natural-language alerts |

Audio runs on CPU separately. This stays within the ≤ 3 concurrent GPU models guideline.

### Hardware Tiers

| Tier | GPU | Supports Through | Cost Range |
| --- | --- | --- | --- |
| Pilot (Phase 1) | Jetson Orin NX / RTX 3060 | 5 FPS, detection + phone + ReID | $300–500 |
| Standard (Phases 2–3) | RTX 4070 / T4 | 15 FPS, + facial + audio + VLM | $500–800 |
| Advanced (Phase 4) | RTX 4080 / A10 | 25–30 FPS, + micro-expression + multi-camera | $800–1,500 |

### Feature Recovery Scorecard

| Original Feature | Status | Phase | Accuracy |
| --- | --- | --- | --- |
| Person detection + zones | Kept (upgraded backbone) | 1 | 74.8 % AP (RTMO) |
| Phone usage detection | Recovered | 1 | 92.5–96 % |
| Person Re-ID (single cam) | Recovered | 1 | Validated (OSNet + DeepSORT) |
| Pose / skeleton logging | Recovered | 1 | Free from RTMO |
| Fatigue (PERCLOS / EAR / MAR) | Recovered | 2 | 92–96 % |
| Gaze / VFOA | Recovered | 2 | Validated (GazeOnce360) |
| Engagement scoring | Recovered | 2 | 96.67 % vs. human expert |
| Audio anomaly detection | Recovered | 3 | F1 96.12 % |
| VLM zero-shot anomaly | Recovered | 3 | 80–92 % AUC-ROC |
| Multi-modal fusion | Recovered | 3 | Reduces false positives |
| Activity classification | Recovered | 4 | Real-time (MediaPipe + LSTM) |
| Object interaction | Recovered | 4 | Grounding DINO |
| Micro-expression (as stress) | Partial — 25+ FPS only | 4 | Validated at 30 FPS |
| Multi-camera handoff | Recovered | 4 | OSNet cross-camera matching |
| Speech transcription | Cut — privacy risk | — | — |
| Deception detection | Cut — no ground truth | — | — |
| Productivity score | Cut — unverifiable | — | — |

**Recovery rate: 14 of 17 features recovered (82 %).** The three that stay cut are the ones with no reliable ground truth or unacceptable privacy trade-offs.