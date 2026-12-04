# VisionGuard

Real-time video activity monitoring and anomaly detection that runs entirely on a
CPU. Point it at a webcam, the browser's camera, an uploaded file or an RTSP
stream, and it tells you — continuously — what the person in frame is doing and
whether anything looks wrong.

No GPU. No frames stored by default. No frame leaves the machine unless you
configure a webhook.

![The monitor page during a live session](docs/assets/monitor.png)

## What it does

- **Nine activity labels, once a second** — focused work, reading, writing,
  talking, phone use, looking away, reaching, idle, absent, plus multiple people
  in frame. 90.6 % accuracy on this project's eight labelled clips.
- **Anomaly scoring you can audit** — the maximum severity of the rules currently
  satisfied, combined with a per-session statistical baseline of how this person
  normally sits and looks at the screen. Every event carries the named signals
  that caused it.
- **Rules as data** — five built-in profiles (exam, workplace, personal,
  security, call centre) are JSON over named signals like `phone_visible` or
  `gaze_off_screen`. Edit them in the dashboard; no code change, no deploy.
- **Live dashboard** — pose skeleton overlay, running timeline, severity gauge,
  event feed, session history and analytics. React + TypeScript.
- **CPU perception stack** — MediaPipe pose and face landmarks, YOLOv8s through
  OpenVINO INT8, and a CLIP stage that recognises partly visible phones and books
  on the subject's body. 128 ms p95 per frame on a GPU-less laptop.
- **Production ready** — JWT auth with roles, Postgres + Alembic, Redis fan-out,
  HMAC-signed webhooks, nightly retention purge, two-image Docker deployment
  behind nginx.

## Quickstart

Five commands, from a fresh clone to a running backend. Windows PowerShell shown;
`uv` and Docker are the only prerequisites.

```powershell
docker compose up -d                                  # Postgres on :55432, Redis on :6379
uv sync --extra ml --group dev                         # Python 3.11 env (several GB)
uv run python scripts/download_models.py               # model weights into models/
uv run alembic upgrade head                            # database schema
uv run uvicorn backend.main:app --reload               # API on http://localhost:8000
```

Then, in a second terminal:

```powershell
cd frontend; npm install; npm run dev                  # dashboard on http://localhost:5173
```

Open <http://localhost:5173>, register (the first account becomes the
administrator), and start a session. The full walkthrough — `.env`, the Celery
worker, macOS and Linux variants, and how to verify each step — is in
[Getting started](docs/getting-started.md).

For a production deployment, use the separate production stack:

```powershell
cp deploy/prod.env.example .env                        # then set JWT_SECRET
docker compose -f docker-compose.prod.yml up -d        # UI on http://localhost:8080
```

See [Deployment](docs/deployment.md).

## Documentation

The docs are an MkDocs site; the signal, setting and rule tables in it are
generated from the source so they cannot drift.

```bash
uv sync --group docs
uv run mkdocs serve
```

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Local setup on Windows, macOS, Linux |
| [Architecture](docs/architecture.md) | Components, data flow, threads, backpressure |
| [Perception](docs/pipeline/perception.md) · [Activity](docs/pipeline/activity.md) · [Anomaly](docs/pipeline/anomaly.md) | How each pipeline stage works |
| [Rule profiles](docs/rules.md) | Signal catalog and every built-in rule |
| [REST API](docs/api.md) · [WebSocket](docs/websocket.md) · [Webhooks](docs/webhooks.md) | Integration surface |
| [Deployment](docs/deployment.md) | Production compose stack, env vars, backups, TLS |
| [Privacy and compliance](docs/privacy.md) | Defaults, retention, consent, deletion |
| [Troubleshooting](docs/troubleshooting.md) | The things people actually hit |
| [Contributing](CONTRIBUTING.md) | Checks, conventions, how to add a rule or signal |

## Requirements

- Python 3.11, [uv](https://docs.astral.sh/uv/)
- Node 20+ for the dashboard
- Docker (Postgres and Redis in development; the whole stack in production)
- x86-64 CPU. 16 GB RAM is enough for four concurrent sessions. No CUDA anywhere.

## Limits

Stated up front rather than discovered later:

- A head-and-shoulders webcam framing hides the hands, which degrades reaching,
  writing and reading. Frame the desk.
- Three declared object classes never fire — earbuds, cheat sheets and
  "unauthorized device" have no COCO equivalent. `scripts/finetune_detector.py`
  ships for whoever wants to fix that.
- The trained GRU activity classifier is not deployed: it lost to the
  deterministic heuristic on leave-one-clip-out evaluation (59 % against 91 %),
  and a gate keeps it out until it wins.
- One API process owns its pipelines; multiple API replicas need sticky routing
  per session.
- No emotion, stress or deception inference — deliberately. It needs frame rates
  this pipeline does not run at, and in the EU it is prohibited in the workplace
  and education settings this software targets (EU AI Act Art. 5(1)(f)).

## Licence

**AGPL-3.0.** See [LICENSE](LICENSE).

This is not a free choice: object detection uses [Ultralytics
YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0, and
VisionGuard links against it. The AGPL's network clause therefore applies to
VisionGuard as a whole.

**What that means in practice.** For an open-source project, a portfolio piece or
internal use, nothing — run it. But if you offer VisionGuard (or a derivative) to
users over a network as part of a product you do not want to open-source, the
AGPL requires you to publish your modified source to those users. The two ways
out are an [Ultralytics enterprise
licence](https://www.ultralytics.com/license), or replacing the detector. The
second is a contained change: the perceptor takes an `object_factory` producing
anything that satisfies the `Detector[ObjectsResult]` protocol in
`backend/perception/perceptor.py`, so a detector built directly on
`openvino.runtime` or `onnxruntime` drops in without touching the rest of the
pipeline. Note that `backend/objects/detector.py` imports Ultralytics for every
backend today, OpenVINO included — it uses the `YOLO` wrapper to load the
exported IR — so the dependency does not go away until that file is replaced.

MediaPipe (Apache-2.0), OpenVINO (Apache-2.0), FastAPI (MIT) and React (MIT) are
all permissive; Ultralytics is the one that sets the licence for everything.
