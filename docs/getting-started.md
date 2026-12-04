# Getting started

This page takes you from a fresh clone to a live monitoring session in the
browser. The backend runs **natively**, not in Docker, because a container cannot
see a USB webcam on Windows or macOS. Docker runs only Postgres and Redis.

If you would rather run the whole thing in containers (no server-side webcam, but
browser camera, file and RTSP sources all work), skip to
[Deployment](deployment.md).

## What you need

| | Version | Why |
|---|---|---|
| Python | 3.11 or 3.12 | `requires-python = ">=3.11,<3.13"` |
| [uv](https://docs.astral.sh/uv/) | 0.9 or newer | Dependency and environment management |
| Node.js | 20 or newer | The dashboard build |
| Docker Desktop (or Docker Engine) | any current | Postgres 16 and Redis 7 |
| Disk | ~8 GB | The `ml` extra is about 5 GB installed; model weights add ~500 MB |
| RAM | 8 GB, 16 GB comfortable | Three perception branches plus Postgres |

No GPU. CUDA is never assumed anywhere, and `torch` is pinned to the CPU wheel
index in `pyproject.toml`.

## Windows

The commands below are PowerShell, run from the repository root.

### 1. Install the Python environment

```powershell
uv sync --extra ml --group dev
```

`--extra ml` pulls MediaPipe, Ultralytics, OpenVINO, ONNX Runtime and the CPU
build of PyTorch. `--group dev` adds pytest, ruff and mypy.

!!! tip "If your C: drive is short on space"
    uv's cache, PyTorch's hub cache and Playwright's browsers all default to
    `%LOCALAPPDATA%`. Point them at another drive **before** the first sync:

    ```powershell
    $env:UV_CACHE_DIR = 'E:\.devcache\uv'
    $env:TORCH_HOME = 'E:\.devcache\torch'
    $env:PLAYWRIGHT_BROWSERS_PATH = 'E:\.devcache\ms-playwright'
    ```

    Set them permanently with `setx` so new shells inherit them. See
    [Troubleshooting](troubleshooting.md#caches-fill-up-the-c-drive).

### 2. Start Postgres and Redis

```powershell
docker compose up -d
docker compose ps
```

This is the dev stack: **Postgres on host port 55432** and **Redis on 6379**,
nothing else. Postgres is on 55432, not 5432, because a locally installed
PostgreSQL service often already owns 5432 or 5433 — see
[Troubleshooting](troubleshooting.md#postgres-port-confusion-5432-5433-55432).

### 3. Configure the environment

```powershell
Copy-Item .env.example .env
```

Then edit `.env`. The only value you must change is `JWT_SECRET`: make it at
least 32 random characters. Everything else has a working default for local
development. The full list of variables is in
[Deployment](deployment.md#environment-variables).

```powershell
# a usable random secret
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

### 4. Download the model weights

```powershell
uv run python scripts/download_models.py
```

This takes several minutes the first time. It fetches the MediaPipe pose and face
landmarker task files and the CLIP ViT-B/32 ONNX encoders, then exports YOLOv8s
to an INT8 OpenVINO IR at 480 px and runs one inference through every runtime to
prove it loads. Weights land in `models/`, which is git-ignored.

Use `--only pose`, `--only face` or `--only objects` to redo one family.

### 5. Create the database schema

```powershell
uv run alembic upgrade head
```

### 6. Run the backend

```powershell
uv run uvicorn backend.main:app --port 8000 --reload
```

Check it:

```powershell
curl http://localhost:8000/healthz   # {"status":"ok"}
curl http://localhost:8000/readyz    # db, redis and all three models should be "ok"
```

`/readyz` returning `503` with `"models": {"objects": "missing"}` means step 4 did
not finish. Swagger UI is at <http://localhost:8000/docs>.

Optionally, in two more terminals, run the background jobs (retention purge,
summary regeneration, offline file replay):

```powershell
uv run celery -A backend.workers.celery_app worker --pool=solo
uv run celery -A backend.workers.celery_app beat
```

`--pool=solo` is not optional on Windows: Celery's default prefork pool does not
work there.

### 7. Run the dashboard

```powershell
cd frontend
npm ci
npm run dev
```

Open <http://localhost:5173>. Vite proxies `/api`, `/ws`, `/healthz` and `/readyz`
to port 8000, so the browser talks to one origin and CORS never applies.

### 8. Create the first admin and start a session

The **first** registered user becomes an administrator, with no invitation and no
token. While no users exist, `GET /api/v1/auth/config` reports
`needs_admin: true`, and the login page shows a "create admin" form instead of
asking for credentials.

![The login page on first run](assets/login.png){ loading=lazy }

Pick a username and a password of at least 10 characters. After that, public
registration is closed unless you set `ALLOW_PUBLIC_REGISTRATION=true`;
administrators create further users under **Settings → Users**.

Then go to **Monitor**, choose a source and a rule profile, and start:

- **Browser camera** — the dashboard captures your webcam with `getUserMedia` and
  streams JPEG frames to the backend over a WebSocket. This works everywhere,
  including when the backend is in a container, and it is the right design for
  remote proctoring. The browser asks for camera permission.
- **Webcam** — the backend opens a local camera by device index (`0`, `1`, …).
  Native runs only.
- **File** — upload a video first; the session replays it faster than real time.
- **RTSP** — an `rtsp://` or `http(s)://` stream URL.

A fresh session spends its first 60 seconds **calibrating**: the baseline model is
collecting clean frames of you sitting normally. Rules are active during
calibration; only the statistical deviation score waits.

## Linux and macOS

Identical, with these differences:

```bash
uv sync --extra ml --group dev
docker compose up -d
cp .env.example .env            # then edit JWT_SECRET
uv run python scripts/download_models.py
uv run alembic upgrade head
uv run uvicorn backend.main:app --port 8000 --reload
# in another shell
uv run celery -A backend.workers.celery_app worker   # prefork is fine here, no --pool=solo
# in another shell
cd frontend && npm ci && npm run dev
```

- **Celery** uses its default prefork pool; drop `--pool=solo`.
- **Webcam device indices** map to `/dev/video*` on Linux. Your user needs to be
  in the `video` group.
- **macOS** asks for camera permission for the *terminal application* running
  uvicorn, not for Python; grant it under System Settings → Privacy & Security →
  Camera. Browser-source sessions avoid this entirely.
- **OpenVINO on a non-Intel CPU** (including Apple Silicon) still works on the CPU
  plugin, but has no iGPU path. If the IR fails to load, set
  `OBJECT_BACKEND=onnx` and `OBJECT_MODEL=yolov8n` with `OBJECT_IMGSZ=640`.

## Verifying your setup

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy backend scripts
uv run pytest                      # integration tests need the compose Postgres
uv run pytest -m models            # real weights, after download_models.py
uv run pytest -m camera            # needs a physical webcam; excluded by default
cd frontend && npm run lint && npm run typecheck && npm test -- --run && npm run build
```

`uv run pytest` skips the `integration` tests with an explicit reason if Postgres
is not reachable on 55432, so a green run without Docker does not mean the
database path was exercised.

Two more things you can do with your own footage:

```bash
# Score perception signals and activity labels against data/sample_videos/labels.csv
uv run python scripts/evaluate_pipeline.py --profile exam_strict

# Measure per-frame latency on a live camera
uv run python scripts/benchmark_pipeline.py --source 0
```

Sample clips are **not** in git. `data/sample_videos/README.md` lists the shots the
evaluation expects.

## Building the documentation

```bash
uv sync --group docs
uv run mkdocs serve      # http://127.0.0.1:8000
uv run mkdocs build --strict
```

The signal, rule-profile and environment-variable tables in this site are
generated from the code by `docs/hooks.py`. If you add a field to `Signals` or
`Settings` without describing it there, `--strict` fails the build.
