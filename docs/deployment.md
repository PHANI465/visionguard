# Deployment

`docker-compose.prod.yml` runs the whole system: Postgres, Redis, a one-shot
migration, the API, a Celery worker, Celery beat, and nginx serving the dashboard
and reverse-proxying everything else.

!!! warning "Two compose files, two jobs"
    `docker-compose.yml` is the **development** stack: Postgres on host port
    **55432** and Redis on **6379**, nothing else, because the dev backend runs
    natively so it can reach a USB webcam. `docker-compose.prod.yml` is this page.
    They are not meant to run at the same time; the production stack publishes
    only port **8080**, so if you do run both, they will not collide.

!!! danger "Webcam sources do not work in Docker"
    A container cannot see a host USB camera on Windows or macOS, and on Linux it
    needs an explicit `/dev/video0` device mapping plus the right group. The other
    three source types work normally:

    - **`browser`** — the dashboard captures the camera with `getUserMedia` and
      streams JPEG frames over `/ws/ingest/{id}`. This is the recommended path,
      and the correct design for remote proctoring anyway.
    - **`file`** — upload a video, the session replays it.
    - **`rtsp`** — any reachable `rtsp://` or `http(s)://` stream.

## The stack

```mermaid
flowchart LR
    U["Browser"] -- ":8080" --> WEB["web · nginx<br/>SPA + reverse proxy"]
    WEB -- "/api/ /ws/ /healthz /readyz /docs" --> API["api · uvicorn<br/>--proxy-headers"]
    API --> PG[("postgres:16-alpine")]
    API --> RD[("redis:7-alpine")]
    WRK["worker · celery"] --> PG
    WRK --> RD
    BEAT["beat · celery beat"] --> RD
    MIG["migrate · alembic upgrade head<br/>runs once, must exit 0"] --> PG
    API -. "models (ro)" .-> MV[["models volume"]]
    WRK -. "models (ro)" .-> MV
    API -. "snapshots, uploads" .-> DV[["appdata volume"]]
    WRK -.-> DV
```

Only `web` publishes a port. `api`, `postgres` and `redis` are reachable only
from inside the compose network, and the startup order is enforced with
healthchecks: `migrate` waits for Postgres to be healthy, `api`/`worker`/`beat`
wait for `migrate` to exit 0, and `web` waits for `api` to report healthy — nginx
resolves `api:8000` once at startup, so it must not start early.

!!! warning "Restart `web` whenever `api` is recreated"
    Because that name is resolved once, replacing the `api` container gives it a
    new address that nginx does not learn about, and every request returns
    **502**. `docker compose -f docker-compose.prod.yml restart web` fixes it in
    a second. This is the price of upstream keepalive, and it shows up in
    practice when you change an environment variable or add a bind mount.

## First deployment

```bash
git clone https://github.com/PHANI465/visionguard.git
cd visionguard

# The production template, not .env.example (which configures a *native* backend)
cp deploy/prod.env.example .env

# Edit .env. At minimum set JWT_SECRET; POSTGRES_PASSWORD and PUBLIC_BASE_URL
# have defaults that only suit a laptop.
python -c "import secrets; print(secrets.token_urlsafe(48))"

# Build and start. Build one image at a time on a small machine: the backend
# image carries PyTorch, OpenVINO, MediaPipe and ONNX Runtime.
docker compose -f docker-compose.prod.yml build api
docker compose -f docker-compose.prod.yml build web
docker compose -f docker-compose.prod.yml up -d
```

Then fill the models volume (next section), and open
<http://localhost:8080>. The first account you register becomes the
administrator — do it immediately, before the port is reachable by anyone else.

```bash
docker compose -f docker-compose.prod.yml ps
curl -s http://localhost:8080/readyz | jq
docker compose -f docker-compose.prod.yml logs -f api
```

### Image sizes

| Image | Size | What dominates it |
|---|---:|---|
| `visionguard-backend` | ~3.4 GB | The `ml` extra: PyTorch (CPU), OpenVINO, MediaPipe, ONNX Runtime, OpenCV, and nncf with its own dependency tree. |
| `visionguard-web` | ~104 MB | `nginx:alpine` plus the built dashboard. |

The backend image contains **no model weights**: they are large, and Ultralytics'
YOLO weights are AGPL-3.0, so redistributing them inside an image is a licence
decision nobody should make by accident.

## Filling the models volume

`/readyz` reports `"models": {"objects": "missing"}` until this is done, and
sessions fail to start. Pick one of two ways.

=== "Bind-mount weights you already have (recommended)"

    If you have already run `scripts/download_models.py` on a machine, mount that
    directory instead of the named volume. `deploy/models-host.yml` does exactly
    that, so there is nothing to write:

    ```bash
    docker compose -f docker-compose.prod.yml -f deploy/models-host.yml up -d
    ```

    Pass **both** `-f` flags on every later command for that stack — `ps`,
    `logs`, `down` — or Compose will fall back to the named volume and the
    containers will be recreated.

    This is the fast, reproducible option, and it keeps the weights under your
    control. Note the file is not called `docker-compose.override.yml` on
    purpose: that name is merged automatically into *every* `docker compose`
    command run in the directory, including the development stack.

=== "Download inside the backend image"

    A `setup` profile service exists for this, and it is the only service with
    write access to the models volume:

    ```bash
    docker compose -f docker-compose.prod.yml --profile setup run --rm models-init
    docker compose -f docker-compose.prod.yml restart api worker
    ```

    This downloads the MediaPipe task files and the CLIP ONNX encoders, then
    exports YOLOv8s to an INT8 OpenVINO IR. It needs network access, several
    minutes, and some CPU — the INT8 calibration runs through `nncf`.

Either way the weights are:

```
models/
├── pose_landmarker_{lite,full,heavy}.task
├── face_landmarker.task
├── clip/                                 # CLIP ViT-B/32 ONNX + prompt embeddings
├── yolov8s_480_int8_openvino_model/      # the default detector
├── yolov8n_openvino_model/               # fallback
└── yolov8n.onnx, yolov8n.pt
```

## Behind a reverse proxy

Two settings have to agree with where users actually connect, or the dashboard
will load and then fail to open its WebSocket:

- **`PUBLIC_BASE_URL`** — the external URL, `http://localhost:8080` by default.
  The API builds each session's `websocket_url` and `ingest_url` from it. Point it
  at nginx, never at the API port.
- **`CORS_ORIGINS`** — must contain the same origin. Behind nginx the dashboard is
  same-origin so this rarely matters, but a separately hosted frontend needs it.
  It is parsed as JSON: `["https://visionguard.example.com"]`.

The compose file keeps them consistent by deriving `CORS_ORIGINS` from
`PUBLIC_BASE_URL`, so setting one is enough.

The `api` service runs uvicorn with `--proxy-headers --forwarded-allow-ips="*"`.
That makes the per-IP rate limiter and the logs see the real client address from
nginx's `X-Forwarded-For` instead of treating every request as coming from the
proxy. Trusting *all* forwarders is only acceptable because **the API port is not
published**: nothing outside the compose network can reach it, so nothing outside
can forge the header. If you ever publish port 8000, replace `*` with nginx's
address — and the image's default `CMD` deliberately omits both flags for that
reason.

### What nginx does

`deploy/nginx.conf`:

- Serves the built SPA, with `/assets/*` (content-hashed by Vite) cached for a
  year as `immutable`, and `index.html` as `no-store` so a new deployment is
  picked up immediately.
- Falls back to `index.html` for unknown paths, so deep links and reloads work on
  React Router routes.
- Proxies `/api/`, `/ws/`, `/healthz`, `/readyz`, `/docs` and `/openapi.json`.
- Forwards WebSocket upgrades with a 3600 s read timeout, because a monitoring
  session holds its socket open for the whole session.
- Disables proxy buffering on `/api/` in both directions: the MJPEG preview is an
  endless stream, and uploads are streamed to disk in 1 MB chunks.
- Sets `client_max_body_size 2048m` to match `MAX_UPLOAD_MB`. **Change both
  together** or a large upload dies at the proxy with a 413 that the API never
  sees.

## TLS

Terminate TLS in front of this stack rather than inside it. Put Caddy, Traefik,
nginx or a cloud load balancer in front of port 8080, and then:

1. Set `PUBLIC_BASE_URL=https://visionguard.example.com`. The API then hands out
   `wss://` WebSocket URLs; getting this wrong gives you a mixed-content error in
   the browser and nothing else.
2. Make sure the terminator sends `X-Forwarded-Proto: https`. nginx already
   forwards it onward.
3. Browsers only grant `getUserMedia` on a secure origin, so **browser-camera
   sessions need HTTPS** anywhere other than `localhost`.

A minimal Caddy front end:

```caddyfile
visionguard.example.com {
    reverse_proxy localhost:8080
}
```

## Environment variables

Every variable below maps to a field of `Settings` in `backend/config.py`. The
table is generated from that class, so it cannot drift from the code.

How they reach the application differs by deployment:

- **Natively** (development): from the process environment and from a `.env` file
  in the repository root. `.env.example` is the template.
- **In the production stack**: `docker-compose.prod.yml` sets each container's
  environment explicitly, substituting `${VARIABLE}` from the root `.env`.
  `deploy/prod.env.example` is the template for that file. The compose file sets
  `DATABASE_URL`, `REDIS_URL`, `CORS_ORIGINS` and the storage paths **itself** and
  ignores any value you put in `.env` for them — inside the compose network
  Postgres is at `postgres:5432`, not `localhost:55432`, and the data directories
  are volumes.

<!-- generated: settings -->

### The ones you must set

| Variable | Why |
|---|---|
| `JWT_SECRET` | Signs every token. The compose file refuses to start without it. At least 32 random characters. Rotating it logs everyone out. |
| `POSTGRES_PASSWORD` | Used to build `DATABASE_URL`. The default is `visionguard`; the database is not published, but change it anyway. |
| `PUBLIC_BASE_URL` | Wrong value means broken WebSockets. |

### The ones worth thinking about

| Variable | Consideration |
|---|---|
| `SAVE_FLAGGED_FRAMES` | Off by default. Turning it on stores a JPEG per anomaly event, and turns VisionGuard into a system that retains images of people. Read [Privacy](privacy.md) first. |
| `RETENTION_DAYS` | The live value is in the database (`PUT /config/retention`); this is only the seed for a fresh install. |
| `MAX_CONCURRENT_SESSIONS` | Each session costs about three busy threads. On a 4-core machine, 4 concurrent sessions at 5 FPS is the practical ceiling. |
| `TARGET_FPS` | Raising it multiplies CPU cost linearly with no accuracy benefit: the windows, durations and thresholds are all calibrated around 5 FPS. |
| `ALLOW_PUBLIC_REGISTRATION` | Leave `false` on anything reachable from a network. |
| `WEBHOOK_ALLOW_PRIVATE_TARGETS` | Disables the SSRF guard. Only on an isolated network. |
| `OBJECT_MODEL` / `OBJECT_IMGSZ` | Must be consistent: an IR exported at 480 px cannot run at 640. |

## Backups

Two things need backing up, and only two.

**Postgres** holds everything that matters: users, sessions, activity logs,
anomaly events, rule profiles, webhooks and settings.

```bash
# Dump (compressed custom format, restorable selectively)
docker compose -f docker-compose.prod.yml exec -T postgres \
  pg_dump -U visionguard -Fc visionguard > visionguard-$(date +%F).dump

# Restore into an empty database
docker compose -f docker-compose.prod.yml exec -T postgres \
  pg_restore -U visionguard -d visionguard --clean --if-exists < visionguard-2026-12-03.dump
```

**The `appdata` volume** holds uploaded videos and anomaly snapshots. These are
referenced by database rows, so back them up together or accept dangling
references.

```bash
docker run --rm \
  -v visionguard_appdata:/data:ro -v "$PWD:/backup" \
  alpine tar czf /backup/appdata-$(date +%F).tar.gz -C /data .
```

Prefix the volume name with your compose project name — `docker volume ls` shows
the real names.

**Redis needs no backup.** It holds pub/sub channels, a last-status cache,
rate-limit counters and the Celery queue. Losing it costs live updates and
in-flight background jobs, not data.

## Upgrades and migrations

```bash
git pull
docker compose -f docker-compose.prod.yml build api
docker compose -f docker-compose.prod.yml build web
docker compose -f docker-compose.prod.yml up -d
```

`up -d` re-runs the `migrate` service, which executes `alembic upgrade head`
before the API starts. If a migration fails, `migrate` exits non-zero and
`api`, `worker` and `beat` **do not start** — you get the old running containers
stopped and nothing broken half-upgraded, rather than an API talking to a schema
it does not understand.

Order of operations for a safe upgrade:

1. **Back up Postgres first.** Alembic migrations are not automatically
   reversible in practice.
2. Build images, then `up -d`.
3. Check `docker compose -f docker-compose.prod.yml logs migrate` for the applied
   revisions.
4. Check `/readyz`.

!!! warning "Running sessions do not survive a restart"
    Pipelines live in the API process. On startup, sessions still marked `active`
    in the database are closed with status `error` and the message "Server
    restarted while the session was running" — they cannot be resumed, because
    the frames are gone. Stop sessions before upgrading, or upgrade when nothing
    is running.

Check for schema drift (no pending model changes) with:

```bash
docker compose -f docker-compose.prod.yml run --rm migrate alembic check
```

## Operations

### Logs

The image sets `LOG_JSON=true`, so every line is a JSON object with a `timestamp`,
`level` and `event` plus structured fields. Pipe them anywhere that parses JSON.

```bash
docker compose -f docker-compose.prod.yml logs -f api | jq -c 'select(.level != "debug")'
```

Useful event names: `visionguard_started`, `session_failed`,
`webhook_failed`, `retention_purge`, `ingest_closed`,
`perception_branch_failed`, `anomaly_snapshot_failed`.

### Background jobs

`beat` schedules one job: the retention purge, nightly at 03:15 UTC. `worker`
executes it, and also handles summary regeneration and offline file replay. The
compose file sets `RETENTION_SCHEDULER=celery`, so the API process leaves the
purge to beat. An admin can also preview and run it from **Settings → Retention**
(`POST /api/v1/config/retention/purge`).

```bash
# Run the purge now
docker compose -f docker-compose.prod.yml exec worker \
  celery -A backend.workers.celery_app call backend.workers.celery_app.purge_expired

# Inspect the worker
docker compose -f docker-compose.prod.yml exec worker \
  celery -A backend.workers.celery_app inspect active
```

`beat` has no healthcheck: it serves no HTTP and answers no inspect ping, so
there is nothing honest to probe. Compose restarts it if the process exits.

### Resource expectations

Measured on a 4-core Intel i5-1240P with 16 GB and no GPU:

| | |
|---|---|
| Per frame, p95 | 128 ms at 5 FPS, 960 px longest side |
| Throughput headroom | ~10.5 FPS of capacity per session |
| Memory per active session | roughly 1–1.5 GB with all three branches loaded |
| Postgres growth | one activity row per second per session, plus one row per anomaly event |

`OMP_NUM_THREADS=2` is set in the image to stop OpenMP from spawning one thread
per core inside each of the three perception threads, which oversubscribes a small
machine badly.

## Scaling and its limits

**`PipelineManager` is in-process.** A session belongs to the API process that
started it, and that process holds the only handle to its pipeline. The event
fan-out is already multi-process safe — events go through Redis pub/sub, so any
replica can serve `/ws/session/{id}` for any session — but the control plane is
not.

So, concretely:

- **Scale up first.** Raise `MAX_CONCURRENT_SESSIONS` and give the container more
  cores. This is the supported path.
- **Do not simply run multiple `api` replicas.** Each replica would start and own
  its own sessions. `POST /sessions`, `PATCH /sessions/{id}`,
  `/preview.mjpg` and `/ws/ingest/{id}` all have to reach **the replica that owns
  that session**, which needs session-affinity routing you would have to build.
  Read-only endpoints and `/ws/session/{id}` are safe on any replica.
- **`worker` scales freely** (`--scale worker=N`): Celery jobs are independent and
  pulled from Redis.
- **Run exactly one `beat`.** Two schedulers mean every scheduled job runs twice.

![Analytics across sessions](assets/analytics.png){ loading=lazy }
