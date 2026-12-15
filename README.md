# VisionGuard

[![CI](https://github.com/PHANI465/visionguard/actions/workflows/ci.yml/badge.svg)](https://github.com/PHANI465/visionguard/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![TypeScript](https://img.shields.io/badge/frontend-React%20%2B%20TypeScript-3178c6)
![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-green)
[![Live demo](https://img.shields.io/badge/live%20demo-visionguard--five--xi.vercel.app-black)](https://visionguard-five-xi.vercel.app)

VisionGuard monitors video in real time and flags unusual activity. It runs entirely on a
laptop CPU. Point it at a webcam, the browser's camera, an RTSP stream or an uploaded video.
Every second it reports what each person in frame is doing, and it raises an alert, with the
reasons behind it, when something looks wrong: a phone at the ear, a second person, eyes off
the screen, someone talking in a silent exam room.

It is built for exam proctoring and workspace monitoring, with privacy-first defaults: no GPU,
no video stored unless a session asks for it, no face recognition, and sound analysed in
memory and thrown away.

**Live demo: [visionguard-five-xi.vercel.app](https://visionguard-five-xi.vercel.app)**

- [Try it on your camera](https://visionguard-five-xi.vercel.app/try): pose tracking, the posture
  and hand cues, and the project's gesture model run in your browser. No video leaves your device.
- [Dashboard demo](https://visionguard-five-xi.vercel.app/login): the full monitoring dashboard
  on sample data (sign-in is pre-filled). No server runs behind it, so the live feed is simulated.

![Session detail: recording, presence swimlane per person, activity timeline and the events behind the score](docs/plan/reports/img/c3-people-section.png)

## What it does

**Perception, entirely on CPU**
- Body pose, face, hands and objects run in parallel on every frame: MediaPipe pose, face
  and hand landmarks, YOLOv8s as an OpenVINO INT8 model, and a CLIP stage that recognises
  partly hidden phones and books.
- Head pose, gaze region, blinks and mouth movement come from the face landmarks.
- Gestures come from a hand model trained for this project on 1.37 million HaGRIDv2 hands.
  It is 99.0 % accurate on held-out subjects for the gestures VisionGuard uses.
- Sound monitoring is optional. YAMNet classifies each second as speech, whispering, a
  ringing phone or noise. A *second voice* is detected when speech is heard but the
  subject's mouth is not moving.

**Understanding**
- Ten activity labels, once a second: focused work, reading, writing, talking, phone use,
  looking away, reaching, idle, absent and multiple people. The classifier is 90.8 % accurate
  on the labelled clips, and the dashboard confirms each change for about 3 seconds before
  showing it, so labels don't flicker.
- Multi-person tracking with a session-scoped ID per person (no face recognition). It
  follows who sits in which seat, who leaves, and each phone episode: calling, texting or
  browsing.
- Anomaly scoring you can audit. The score is the highest severity among the rules that
  currently hold, plus a per-session statistical baseline of how this person normally sits
  and looks. Every alert lists the signals that caused it.
- Rules are data. Five built-in profiles (exam, workspace, personal, security, call centre)
  are JSON over 46 named signals such as `phone_visible`, `gaze_off_screen` or
  `second_voice`. You edit them in the dashboard, with no code change.

**Operating it**
- Camera setup step. Monitoring starts only after the person has been framed correctly for
  2 seconds. A guide box stays on screen, the person is asked to readjust if they drift out
  of it, and monitoring pauses if the camera itself moves.
- Live dashboard: pose and object overlays, a proctor grid that sorts sessions worst-first,
  alert sound and acknowledgement, and keyboard shortcuts.
- Optional session recording with a review screen. Every alert can be marked right or
  wrong, and labelled clips can be exported for evaluation and retraining.
- Analytics, printable session reports, CSV export and HMAC-signed webhooks.
- Controlled releases for the gesture model (staging only, off by default). A candidate goes
  live only if it passes a fixed quality gate against the current release, a shadow run can
  watch it, and a rollback takes one command. [Overview](https://visionguard-five-xi.vercel.app/release)
  and [case study](docs/model-release/case-study.md).
- Retention: old sessions, recordings and uploads are purged daily, with a dry-run preview.

## How it works

```mermaid
flowchart LR
    subgraph Sources
        W[Webcam / RTSP]
        B[Browser camera + mic<br/>WebSocket ingest]
        F[Uploaded video]
    end
    subgraph Pipeline["Pipeline (one per session, CPU)"]
        P[Perception<br/>pose · face · hands · objects · CLIP]
        A[Audio<br/>YAMNet]
        G[Framing gate]
        T[People tracking<br/>seats · phone episodes]
        C[Activity classifier<br/>1 Hz]
        R[Rule engine +<br/>baseline scorer]
    end
    S[(Postgres)]
    X[Redis pub/sub]
    UI[React dashboard]
    H[Webhooks]

    W & B & F --> P --> G --> T --> C --> R
    B -. sound .-> A --> R
    R --> S
    R --> X --> UI
    R --> H
```

- **Backend:** Python 3.11, FastAPI, SQLAlchemy and Alembic on Postgres, Redis for
  WebSocket fan-out, Celery for background jobs.
- **Models:** MediaPipe Tasks, Ultralytics YOLOv8s exported to OpenVINO INT8, CLIP
  ViT-B/32 (ONNX), YAMNet, and a gesture MLP trained here. All run on the CPU.
- **Frontend:** React, TypeScript and Vite, with TanStack Query, API types generated from
  the OpenAPI spec, Zod validation of live messages, Recharts, and an MSW mock backend for
  tests.
- **Ops:** Docker images (backend and nginx frontend), a production compose stack,
  GitHub Actions CI, and an MkDocs documentation site.

## Results

| Measure | Value |
|---|---|
| Activity accuracy, 8 labelled clips, one prediction a second | **90.8 %** (396/436) from the classifier; 83.7 % (365/436) as shown, after smoothing |
| Label switches on those clips, before and after smoothing | 52 → 21 |
| Latency per frame, p95, GPU-less laptop | **128 ms** (budget 150 ms); 124 and 131 ms in two later runs with hand tracking added |
| Gesture model, held-out HaGRIDv2 subjects (233k hands) | **94.4 %** across 31 classes, **99.0 %** on the 8 used |
| Rude-gesture precision / recall | 0.995 / 0.968 |
| Sound classification | about 5 ms per second of audio |
| Automated tests | 525 backend (unit, integration, real-model), 219 frontend unit, Playwright end-to-end |

The activity classifier is a set of rules, and its thresholds were developed on these same 8
clips, so 90.8 % describes these clips rather than new rooms and people. Smoothing costs accuracy
because a change is shown late: 42 of the 45 predictions it turns wrong fall within 6 seconds of
one. Details: [Measured accuracy](docs/pipeline/activity.md#measured-accuracy).

Where a learned model did not beat the simple baseline, it was not shipped. The GRU
activity classifier reached 59 % against the heuristic's 91 % on leave-one-clip-out
evaluation, so a gate keeps it out until retraining on more data makes it win.

## Engineering practices

- **Fixed contracts:** typed core types, a protocol per pipeline stage, and a written
  API/WebSocket contract. The frontend's API types are generated from the backend's
  OpenAPI schema.
- **Strict checks:** mypy strict, Ruff, ESLint and TypeScript strict. CI fails below 85 %
  backend coverage, and the frontend has its own coverage thresholds.
  No suppressions without a stated reason.
- **Durations come from frame timestamps, never wall-clock time,** so file replays and
  live sessions behave the same and tests are deterministic.
- **Documentation generated from code:** the signal, setting and rule tables in the docs
  site come from the source, and the strict docs build fails when something is
  undocumented.
- **Graceful degradation:** a failing perception or audio branch is switched off and
  logged, never fatal, and a session survives camera reconnects.

## Status

**Done**
- Core pipeline: perception, activity classification, rule engine plus baseline scoring,
  REST/WebSocket API, dashboard, auth with roles, webhooks, Docker deployment, docs site.
- Multi-person tracking, seats, presence and phone episodes. Proctor grid with
  worst-first sorting.
- Fixes from live testing: phone-call detection, smoothing of labels that flicker, standing
  and leaving the seat, looking-down rules, and a severity table.
- Session recording, a review screen to label alerts, and evaluation-clip export.
- Hand landmarks, the trained gesture model, writing versus phone-scrolling, hands hidden
  below the desk, and a phone held edge-on at the ear.
- Camera setup step, one framing range per session, readjust prompts and camera-move
  pause.
- Sound monitoring: speech, whispering, ringing, background noise and a second voice.
- Daily retention purge with dry run, and a clean-up panel for admins.
- Release workflow for the gesture model: quality gate, staging activation, shadow
  monitoring and rollback, rehearsed with an injected fault.
- Public demo site on Vercel: the dashboard on sample data, and an in-browser page that runs
  pose tracking and the trained gesture model on the visitor's camera.

**Roadmap**
- [ ] Fine-tune the phone detector on domain-matched webcam frames from recorded sessions.
      Generic COCO phones did not transfer.
- [ ] Retrain the GRU activity model on labelled recordings, and evaluate on the OEP and
      Mendeley exam-cheating datasets.
- [ ] Earbud and hearing-aid detection, with a per-session exemption (needs real data).
- [ ] A vision-language model as a second opinion on high-severity alerts.
- [ ] Fatigue view: PERCLOS, blink rate and yawning.
- [ ] Combine held-phone and speech evidence for phone-call detection. Add sound for
      server-side webcam and RTSP sources.
- [ ] Study the effect of spectacles on face and gaze signals.

## Quickstart

Prerequisites: Python 3.11 with [uv](https://docs.astral.sh/uv/), Node 22, and Docker.
PowerShell is shown; the commands are the same on macOS and Linux.

```powershell
docker compose up -d                                  # Postgres on :55432, Redis on :6379
uv sync --extra ml --group dev                        # Python env (several GB)
uv run python scripts/download_models.py              # model weights into models/
uv run alembic upgrade head                           # database schema
uv run uvicorn backend.main:app --port 8000           # API on http://localhost:8000
```

In a second terminal:

```powershell
cd frontend; npm install; npm run dev                 # dashboard on http://localhost:5173
```

Open <http://localhost:5173> and register; the first account becomes the administrator.
Then start a session. The optional gesture model is trained with
`uv run python scripts/train_gestures.py`; without it, rules classify the gestures.
[Getting started](docs/getting-started.md) has the full walkthrough.

For production: `cp deploy/prod.env.example .env`, set `JWT_SECRET`, then
`docker compose -f docker-compose.prod.yml up -d` (UI on <http://localhost:8080>). See
[Deployment](docs/deployment.md).

Checks:

```powershell
uv run ruff check . ; uv run mypy backend ; uv run pytest          # backend
cd frontend; npm run lint ; npm run typecheck ; npm test -- --run   # frontend
```

## Privacy and responsible use

- No video is stored unless a session opts in to recording. Snapshots of flagged moments
  are off by default and blur every face.
- No face recognition, no voice identification, no speech transcription. People are
  tracked by seat within a session, not by identity.
- No emotion, stress or deception inference. It needs frame rates this pipeline does not
  run at, and the EU AI Act bans it in workplaces and education (Art. 5(1)(f)).
- Configurable retention, admin-only deletion, and a consent step before monitoring.

Monitoring people is regulated almost everywhere. [Privacy and compliance](docs/privacy.md)
covers the defaults, retention, consent and deletion.

## Documentation

| | |
|---|---|
| [Architecture](docs/architecture.md) | Components, data flow, threads, backpressure |
| [Perception](docs/pipeline/perception.md) · [Activity](docs/pipeline/activity.md) · [Anomaly](docs/pipeline/anomaly.md) | How each pipeline stage works |
| [Rule profiles](docs/rules.md) | Signal catalog and every built-in rule |
| [REST API](docs/api.md) · [WebSocket](docs/websocket.md) · [Webhooks](docs/webhooks.md) | Integration surface |
| [Deployment](docs/deployment.md) | Production stack, settings, backups, TLS |
| [Privacy and compliance](docs/privacy.md) | Defaults, retention, consent, deletion |
| [Troubleshooting](docs/troubleshooting.md) | Common problems |
| [Contributing](CONTRIBUTING.md) | Checks, conventions, adding a rule or signal |

Serve the docs locally with `uv sync --group docs` and then `uv run mkdocs serve`.

## How it was built

I directed this project: the requirements, the product and privacy decisions, and the
live testing. I built it with AI coding agents. Claude Code acted as technical lead.
Codex and Cursor worked on parallel streams (perception, intelligence, frontend, infra),
each in its own git worktree, against written briefs and fixed API contracts. Every merge
was reviewed, and the stream's acceptance checks were rerun before it landed. The plan,
briefs, contracts and stream reports are in [docs/plan/](docs/plan/).

## Licence

**AGPL-3.0**; see [LICENSE](LICENSE). Object detection uses
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0, so the
licence applies to VisionGuard as a whole. The detector sits behind a protocol
(`Detector[ObjectsResult]`), so a permissively licensed detector built on OpenVINO or ONNX
Runtime can replace it. MediaPipe, OpenVINO, FastAPI and React are permissive.

Gesture training data: [HaGRIDv2](https://github.com/hukenovs/hagrid) (CC BY-SA 4.0).
