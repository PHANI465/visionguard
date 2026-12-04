# Architecture

VisionGuard is a layered, event-driven pipeline wrapped in a FastAPI application.
Each layer has one job and a typed contract with the next, so a stage can be
replaced without touching the rest. Those contracts live in `backend/core/`:
`types.py` (pipeline dataclasses), `features.py` (the feature-vector layout),
`rules.py` (the rule-profile schema), `events.py` (the wire format) and
`protocols.py` (the structural interfaces each stage satisfies).

## Data flow

```mermaid
flowchart TB
    subgraph capture["Capture · backend/capture"]
        WEBCAM["webcam<br/>OpenCV device"]
        RTSP["rtsp<br/>FFmpeg"]
        FILE["file<br/>uploaded video"]
        BROWSER["browser<br/>JPEG over WS"]
        PACE["Frame pacing<br/>newest frame wins"]
        WEBCAM --> PACE
        RTSP --> PACE
        FILE --> PACE
        BROWSER --> PACE
    end

    subgraph perception["Perception · 3 parallel threads"]
        POSE["Pose<br/>MediaPipe, 33 landmarks"]
        FACE["Face and gaze<br/>MediaPipe, 478 landmarks"]
        OBJ["Objects<br/>YOLOv8s INT8 OpenVINO<br/>+ CLIP region stage"]
    end

    FUSE["Fusion<br/>114-float vector + named Signals"]
    ACT["Activity<br/>heuristic-v2, GRU behind a gate<br/>6 s window, 1 Hz"]
    ANOM["Anomaly<br/>max(rules) vs Ledoit-Wolf baseline<br/>EMA + hysteresis"]
    BUS["EventBus<br/>in-process, async, ordered"]

    PACE -- "Frame" --> POSE
    PACE -- "Frame" --> FACE
    PACE -- "Frame" --> OBJ
    POSE -- "PoseResult" --> FUSE
    FACE -- "GazeResult" --> FUSE
    OBJ -- "ObjectsResult" --> FUSE
    FUSE -- "FusedFeatures" --> ACT
    FUSE -- "FusedFeatures" --> ANOM
    ACT -- "ActivityPrediction" --> ANOM

    FUSE -- "overlay" --> BUS
    ACT -- "activity" --> BUS
    ANOM -- "anomaly / status" --> BUS

    BUS --> DB[("Postgres<br/>activity_logs, anomaly_events,<br/>session_summaries")]
    BUS --> REDIS["Redis pub/sub<br/>vg:session:{id}"]
    BUS --> HOOKS["Webhook dispatcher<br/>HMAC-signed, retried"]
    REDIS --> WS["WebSocket<br/>/ws/session/{id}"]
    WS --> UI["React dashboard"]
```

The pose branch feeds the face branch one value — the primary person's head
landmarks, used to decide which detected face belongs to the subject — and the
face branch excludes the time it spends waiting for that from its own latency
measurement. Everything else is independent.

## Layers

### Capture (`backend/capture`)

Four source types implement one `FrameSource` protocol. Live sources (webcam,
RTSP, browser) run a reader thread and keep only the **newest** frame: when the
pipeline is slower than the camera, old frames are discarded rather than queued,
and `frames_dropped` counts them. File sources are the opposite — they are not
live, so they seek rather than skip, and a file session runs as fast as the CPU
allows (about 2× real time on the reference laptop).

Every frame is downscaled so its longest side is at most `FRAME_MAX_SIDE` (960),
converted to contiguous RGB, and stamped with a monotonic sequence number and a
timestamp. For files the timestamp is the video's presentation time, not the wall
clock, which is what makes a replay produce the same durations as a live run.

RTSP and webcam sources reconnect with exponential backoff (0.5 s doubling to
8 s) up to `SOURCE_RECONNECT_MAX_ATTEMPTS` before failing the session; the
dashboard sees `state: "reconnecting"` in the meantime.

### Perception (`backend/pose`, `backend/gaze`, `backend/objects`, `backend/perception`)

Three branches, one `ThreadPoolExecutor` of exactly three workers, one frame at a
time. A branch that raises is logged, returns an empty result, and is torn down
and rebuilt after 10 consecutive failures — so a wedged model does not kill the
session. Per-branch latency is reported in `FusedFeatures.latency_ms` and
surfaced in the `status` WebSocket message.

Details, thresholds and the dataclasses that hold them are on
[Perception](pipeline/perception.md).

### Fusion (`backend/perception/fusion.py`)

Fusion produces two things from the three branch results:

- **A feature vector** of 114 float32 values, versioned by
  `FEATURE_SCHEMA_VERSION`. Pose coordinates are centred on the shoulder midpoint
  and divided by shoulder width, which makes them invariant to how far the person
  sits from the camera.
- **`Signals`** — about two dozen named scalars and booleans. This is what rules
  and the heuristic classifier read, and what the rule editor in the dashboard
  offers you. A rule refers to a signal by its field name.

<!-- generated: feature-schema -->

Fusion is also where cross-branch judgements happen: a pose with neither a face
nor a YOLO person box is discarded as a phantom; `person_count` is the maximum of
the three counts, so a subject turned away from the camera stays present; a phone
box is "near hand" if it overlaps a wrist, index or thumb landmark; a detected
screen narrower than 20 % of the frame is treated as room furniture rather than a
second monitor.

### Activity (`backend/activity`)

A sliding window of 30 frames (6 s at 5 FPS) is classified every 5 frames (1 Hz).
Two classifiers exist behind one protocol: a deterministic heuristic that works on
day one with no training data, and a small GRU over feature sequences. A gate
loads the GRU only if its stored leave-one-clip-out metrics beat the heuristic's;
today they do not, so the heuristic runs alone. See
[Activity classification](pipeline/activity.md).

### Anomaly (`backend/anomaly`)

Two independent opinions, combined:

- **Rules.** Each rule is `signal <op> value` held continuously for
  `min_duration_s`. The frame's rule score is the **maximum** severity among
  satisfied rules, never a sum.
- **Baseline.** Per session, a Ledoit–Wolf shrunk Gaussian over a 27-dimensional
  robust subset of the feature vector (upper-body landmarks, head angles, iris
  offset), fitted on clean frames only — person present, no rule firing — then
  scored as a chi-square tail probability.

The combination is smoothed with a frame-rate-corrected EMA and converted to a
severity level with hysteresis, so a score hovering on a threshold does not
flicker. See [Anomaly scoring](pipeline/anomaly.md).

### Events (`backend/events`, `backend/api`)

One `EventBus` per API process. Pipeline threads call `emit()`, which is
thread-safe and never blocks; the event is queued on the event loop and fanned
out **in order** to three subscribers:

| Subscriber | Does |
|---|---|
| `DbWriter` | Batches activity and anomaly rows (0.5 s or 100 rows) into Postgres, and writes the session summary when a session ends. |
| `RedisPublisher` | Publishes every event as JSON to `vg:session:{id}`, and caches the latest `status` and `activity` so a reconnecting browser gets current state immediately. |
| `WebhookDispatcher` | Matches active webhooks, then delivers in background tasks so HTTP latency never reaches the bus. |

WebSocket clients subscribe to the Redis channel rather than to the bus, which is
why fan-out works across processes and replicas even though the pipeline itself
does not.

## Threading model

```mermaid
flowchart LR
    subgraph proc["One API process"]
        LOOP["asyncio event loop<br/>FastAPI, WebSockets, EventBus fan-out"]
        subgraph sess["Per session · SessionRunner thread"]
            READ["read frame"]
            P1["pose thread"]
            P2["face thread"]
            P3["objects thread"]
            REG["CLIP region thread<br/>one frame behind"]
            POST["fuse, classify, score, emit"]
            READ --> P1 --> POST
            READ --> P2 --> POST
            READ --> P3 --> POST
            P3 -. "previous person box" .-> REG
            REG -.-> P3
        end
        CAPT["capture reader thread<br/>live sources only"]
        CAPT --> READ
        POST -- "emit, thread-safe" --> LOOP
    end
```

- The **event loop** owns all HTTP and WebSocket work and all database writes. No
  pipeline code runs on it.
- Each session owns a **`SessionRunner` thread** that reads, perceives, classifies,
  scores and emits, strictly in order for that session. Up to
  `MAX_CONCURRENT_SESSIONS` (4) run at once; session creation returns `409`
  with code `capacity` beyond that.
- Perception adds **three threads per session**, plus one for the CLIP region
  stage, which deliberately runs one frame behind on the previous frame's person
  box so it never blocks the main path.
- Model loading takes about 3.5 s, so `POST /sessions` starts the pipeline in a
  worker thread rather than stalling the event loop.
- Blocking calls that must happen on the loop's behalf — JPEG decode for browser
  ingest, pipeline shutdown — go through `anyio.to_thread.run_sync`.

Because `PipelineManager` is in-process, a session belongs to the API process that
started it. See [Scaling and its limits](deployment.md#scaling-and-its-limits).

## Backpressure

The system is CPU-bound at the perception stage, and the design choice everywhere
is to **drop the cheapest thing first**.

1. **At the source.** Live sources keep only the newest frame. If perception takes
   300 ms, a 30 FPS camera simply loses the frames in between; the session stays
   current instead of falling behind. Browser ingest additionally sends
   `{"type":"throttle","fps":N}` when a client exceeds 1.5× the target rate, and
   caps a frame at 2 MB.
2. **At the event bus.** Past `EVENT_QUEUE_MAX_DEPTH` (1000) queued events,
   **overlay messages are dropped first** — a new overlay arrives next frame, and
   losing one only means the skeleton drawing skips a beat. If the incoming event
   is itself an overlay it is discarded; otherwise the oldest queued overlay is
   evicted to make room. Activity, anomaly, status and session events are **never**
   dropped, and the queue is allowed to exceed its soft limit for them. Drops are
   counted in `BusStats.dropped_overlays`.
3. **At the webhook dispatcher.** Deliveries run as background tasks behind a
   semaphore of 16, so a slow endpoint delays only itself.

Nothing in the pipeline uses wall-clock time for durations. Rule durations, EMA
decay, the evidence window, the baseline window and the object evidence hold are
all measured on **frame timestamps**, which is what makes a file replay score
identically to a live run.

## Storage

Postgres holds users and refresh tokens, sessions and their summaries, activity
logs, anomaly events, rule profiles, webhooks, uploads and the mutable
application settings. Schema changes go through Alembic
(`uv run alembic upgrade head`); the layout is documented in
`docs/plan/03-DATA.md`.

Redis holds no durable state: pub/sub channels, the last-status cache, the
rate-limit counters and the Celery queue. Losing it costs live updates, not data.

Frames are not stored at all unless `SAVE_FLAGGED_FRAMES=true`, and then only one
JPEG per anomaly event, with every detected face blurred. See
[Privacy and compliance](privacy.md).
