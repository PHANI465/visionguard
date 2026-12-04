# Troubleshooting

Problems people actually hit, in rough order of how often.

## Postgres port confusion: 5432, 5433, 55432

VisionGuard's development Postgres is published on **host port 55432**, not 5432.
That is not arbitrary: a locally installed PostgreSQL service frequently already
owns 5432, and on the machine this project was developed on, a PostgreSQL 14
service listens on **5433**. Picking 55432 avoids both.

So there can be three Postgres instances on one machine:

| Port | What |
|---|---|
| 5432 | A locally installed PostgreSQL, if you have one |
| 5433 | A second local cluster — PostgreSQL 14 on the reference machine |
| **55432** | **The compose Postgres that VisionGuard uses in development** |

**Symptoms of connecting to the wrong one**

- `relation "sessions" does not exist` — you are talking to a local Postgres that
  has a `visionguard` database but no VisionGuard schema. Run
  `uv run alembic upgrade head` against the right URL, or fix `DATABASE_URL`.
- `password authentication failed for user "visionguard"` — a local cluster
  answered on the port you asked for, with different credentials.
- Integration tests skipped with "Postgres not reachable on localhost:55432" —
  the compose stack is not running. `docker compose up -d`.

**Check which one you reached**

```powershell
docker compose ps                       # should show 0.0.0.0:55432->5432/tcp
docker compose exec postgres psql -U visionguard -d visionguard -c '\dt'
Get-NetTCPConnection -LocalPort 5432,5433,55432 -State Listen | Select-Object LocalPort, OwningProcess
```

**In production this port does not exist.** `docker-compose.prod.yml` publishes
nothing for Postgres; the API reaches it at `postgres:5432` on the compose
network. Do not copy a development `DATABASE_URL` into a production `.env` — the
production compose file sets it itself for exactly this reason.

## `/readyz` says a model is missing

```json
{"status":"degraded","db":"ok","redis":"ok","models":{"pose":"ok","face":"ok","objects":"missing"}}
```

Sessions will fail to start. The readiness check looks for
`pose_landmarker_{POSE_MODEL}.task`, `face_landmarker.task`, and — for objects —
any of `{OBJECT_MODEL}_openvino_model/`, `{OBJECT_MODEL}.onnx` or
`{OBJECT_MODEL}.pt` under `MODELS_DIR`.

```bash
uv run python scripts/download_models.py             # native
# or, in the production stack:
docker compose -f docker-compose.prod.yml --profile setup run --rm models-init
docker compose -f docker-compose.prod.yml restart api worker
```

If `objects` stays missing after a successful download, `OBJECT_MODEL` does not
name what was exported. The default is `yolov8s_480_int8`, which produces
`models/yolov8s_480_int8_openvino_model/`. `download_models.py` refuses to finish
when these disagree, so trust its error message.

## `Missing auto weights for .../yolov8s_480_int8`, or detections are nonsense

An OpenVINO IR is compiled for **one input shape**. `OBJECT_IMGSZ` must equal the
size the IR was exported at: 480 for the default, 640 for the `yolov8n` fallback.
Mixing them loads a mismatched graph — sometimes loudly, sometimes just with
garbage boxes.

```bash
# default
OBJECT_MODEL=yolov8s_480_int8  OBJECT_IMGSZ=480
# fallback
OBJECT_MODEL=yolov8n           OBJECT_IMGSZ=640
```

Force a runtime with `OBJECT_BACKEND=openvino|onnx|torch`; `auto` prefers
OpenVINO, then ONNX, then PyTorch.

## `*.errors.txt` files appear in the repository root

Files named like `VISA_...errors.txt` are dumps written by the **Intel Graphics
Compiler** when OpenVINO enumerates or compiles for the integrated GPU. They are
harmless and already git-ignored (`.gitignore` has `*.errors.txt`). Delete them.

VisionGuard asks for the **CPU** device explicitly everywhere, so these appear
from device probing rather than from inference going to the iGPU. If they keep
coming back and bother you, pin the runtime to ONNX
(`OBJECT_BACKEND=onnx`, with `OBJECT_MODEL=yolov8n` and `OBJECT_IMGSZ=640`) and
the OpenVINO plugin is never loaded. You lose a little throughput.

The iGPU is not a speed-up path worth chasing here. The budget is p95 ≤ 150 ms per
frame and the CPU measures 128 ms; the perception stages run in three parallel
threads that an iGPU would serialise.

## Celery exits immediately on Windows

```
ValueError: not enough values to unpack (expected 3, got 0)
```

Celery's default prefork pool does not work on Windows. Use the solo pool:

```powershell
uv run celery -A backend.workers.celery_app worker --pool=solo
uv run celery -A backend.workers.celery_app beat
```

`--pool=solo` runs one task at a time in the main process — fine for the retention
purge, summary regeneration and file replay, which is all the worker does. In
Docker (Linux) the default prefork pool is used, with `--concurrency=2`.

If the worker starts but no task ever runs, check that `REDIS_URL` is the same for
the worker as for the API: the broker is Redis, and a worker on a different
database number will sit silently idle.

## Caches fill up the C: drive

uv's package cache, PyTorch's hub cache and Playwright's browsers all default
under `%LOCALAPPDATA%`. The `ml` extra alone is several GB, and the cache holds
another copy.

Set these **before** the first `uv sync`, and permanently so new shells inherit
them:

```powershell
setx UV_CACHE_DIR            'E:\.devcache\uv'
setx TORCH_HOME              'E:\.devcache\torch'
setx HF_HOME                 'E:\.devcache\huggingface'
setx PLAYWRIGHT_BROWSERS_PATH 'E:\.devcache\ms-playwright'
setx UV_LINK_MODE            'copy'
```

Open a new terminal afterwards — `setx` does not affect the current one.

`UV_LINK_MODE=copy` matters when the cache and the project are on **different**
drives: uv hard-links from its cache by default, which cannot cross a volume
boundary, and it will warn and fall back on every sync without this.

Reclaim space with `uv cache prune` (removes unused entries) or `uv cache clean`
(removes everything).

**Docker's disk is separate.** On Windows the WSL data disk defaults to
`%LOCALAPPDATA%\Docker`. The backend image is about 3.4 GB and the build cache
several more. Move it in Docker Desktop → Settings → Resources → Advanced → "Disk
image location", and check that setting before a build if C: is tight.

## The camera does not work

**In the browser (the `browser` source type)**

- `getUserMedia` requires a **secure origin**. `http://localhost` counts;
  `http://192.168.1.50:8080` does not. Put TLS in front of it.
- Check the browser's site permissions — a previously denied camera prompt is
  remembered and never asked again.
- Another application holding the camera blocks the browser. Close Teams, Zoom,
  the Windows Camera app.
- `frames_processed` stuck at 0 in the `status` message, while your browser shows
  it is sending: the ingest socket probably closed. Look for `ingest_closed` in
  the API log and for close code `4404` — the session must be `source_type:
  "browser"` **and** still active.

**Server-side (`webcam`)**

- Only when the backend runs natively. In Docker there is no camera.
- `source_id` is a device index as a string: `"0"`, `"1"`.
- Windows tries DirectShow and then Media Foundation; "Cannot open webcam source"
  after both usually means another application has it.
- Windows 11: Settings → Privacy & security → Camera → "Let desktop apps access
  your camera" must be on. The permission belongs to the terminal that runs
  uvicorn.
- macOS prompts the **terminal application**, not Python. Grant it under System
  Settings → Privacy & Security → Camera, then restart the terminal.
- Linux: the device is `/dev/video*` and your user needs to be in the `video`
  group. `v4l2-ctl --list-devices` enumerates them.

## WebSocket reconnect loops

Check the close code first — it is the whole diagnosis.

| Code | Cause | Fix |
|---|---|---|
| `4401` | Missing, invalid or expired `?token=` | Refresh the access token and reconnect **once**. A stale token in a retry loop is the usual culprit. |
| `4403` | Role too low (`viewer` for ingest) | Stop retrying. Use a `monitor` account for ingest. |
| `4404` | No such session, or not an active browser session | Stop retrying. |
| `1006` with no code | The connection never completed | A proxy is not forwarding the upgrade. See below. |

If the handshake fails outright behind your own reverse proxy, it is almost always
missing upgrade headers or a short read timeout. `deploy/nginx.conf` shows what is
needed: `proxy_http_version 1.1`, `Upgrade`/`Connection` headers, and
`proxy_read_timeout 3600s`.

The dashboard never hardcodes a WebSocket URL: it prefers the session's
`websocket_url`/`ingest_url`, and otherwise derives the origin from
`window.location`. If those URLs point at the wrong host, `PUBLIC_BASE_URL` is
wrong — see [Deployment](deployment.md#behind-a-reverse-proxy).

## Uploads fail at some size

A 413 that the API never logged came from nginx. `client_max_body_size` in
`deploy/nginx.conf` and `MAX_UPLOAD_MB` must be changed **together**; they are
both 2048 MB by default.

A 413 *with* `{"code":"payload_too_large"}` is the API enforcing
`MAX_UPLOAD_MB` while streaming to disk, which is working as designed — a partial
file is removed rather than left behind.

## Sessions are refused with 409 `capacity`

`MAX_CONCURRENT_SESSIONS` (default 4) pipelines are already running. Each costs
about three busy threads. Either stop a session, or raise the limit and give the
machine more cores. The error is deliberate: queueing a monitoring session that
is supposed to be live would be worse than refusing it.

## "Server restarted while the session was running"

Pipelines live in the API process, so a restart cannot resume them. On startup,
sessions still marked `active` are closed with status `error` and that message,
and a summary is stored from whatever was recorded. Stop sessions before
restarting or upgrading.

## Frames are being dropped / FPS is below target

`frames_dropped` climbing in the `status` message means the source discarded
frames because perception was still busy. That is the designed behaviour — the
newest frame always wins, so the session stays current instead of lagging — but a
steady climb means you are asking for more than the machine can do.

- `latency_ms_p95` well above 150 ms: reduce load. Lower
  `MAX_CONCURRENT_SESSIONS`, or `FRAME_MAX_SIDE` from 960, or switch to
  `POSE_MODEL=lite`.
- Do not raise `TARGET_FPS`. The windows, durations and thresholds are calibrated
  around 5 FPS, and raising it costs CPU linearly for no accuracy gain.
- Overlay drops (the skeleton stuttering while labels stay correct) are the event
  bus shedding the cheapest message type first. Nothing is lost from the record.

## Alerts fire during normal work

- **A shirt logo read as a phone.** The CLIP region stage occasionally reads a
  chest logo as a phone for about 1.5 s. `exam_strict` answers this with
  `min_duration_s: 2.0` on `phone_detected`. If you shortened it, that is why.
- **A monitor behind the subject.** Screens narrower than 20 % of the frame are
  ignored as room furniture. A real second monitor further away than that is
  ignored too — that is the deliberate trade.
- **"Medium with no flags."** Should no longer happen: the baseline deviation
  alone is capped at the middle of the low band, so medium and high require rule
  evidence. If you see it, the profile's `thresholds` have been edited such that
  `low` and `medium` are very close together.
- **Looking away while reading.** Gaze-off only counts when the subject is
  neither reading nor writing. If `book_visible` is not firing for your material
  — loose sheets of paper, for example, which is the cheat-sheet case and not
  implemented — reading will not be recognised and looking down will register as
  looking away.

Raise `min_duration_s` before you lower `severity`: it removes false positives
instead of hiding real ones. See [Rule profiles](rules.md#choosing-min_duration_s).

## The baseline never finishes calibrating

The status message carries the reason, e.g. `Baseline collected 83 of 150
required clean frames`. The baseline needs 150 frames with a person **and** a face
present and **no rule active**, within three times `baseline_window_s`. Causes:

- The subject is not in frame, or the face is not visible (turned away, dark,
  backlit).
- A rule is firing constantly, so every frame is excluded. Check `flags` in the
  `anomaly` messages.

When it gives up, rules keep working and the state moves to `running`. Only the
statistical deviation score is lost.

## `mkdocs build --strict` fails

- `Settings.X has no entry in SETTING_DOCS` — a setting was added. Describe it in
  `docs/hooks.py`. This is intentional: the generated tables are not allowed to
  go stale.
- `contains a link ... not found among documentation files` — a page was renamed
  or a link typed wrong. Anchor fragments are validated too.
- `A reference to 'x.md' is included in the 'nav' configuration` — the file does
  not exist, or `exclude_docs` in `mkdocs.yml` excludes it.

```bash
uv sync --group docs
uv run mkdocs build --strict
```

## Docker build problems

- **Out of disk.** The backend image is ~3.4 GB and the build cache more. Check
  Docker Desktop's disk image location, and `docker builder prune`.
- **Builds are killed on a 16 GB machine.** Build one image at a time:
  `docker compose -f docker-compose.prod.yml build api`, then `... build web`.
- **nginx exits with `host not found in upstream "api"`.** `web` started before
  `api` was healthy. The compose file already orders them with
  `depends_on: condition: service_healthy`; check whether an override removed it.
- **Everything returns 502 after a change.** nginx resolves `api:8000` once at
  startup, so recreating the `api` container leaves it pointing at an address
  that no longer exists. `docker compose -f docker-compose.prod.yml restart web`.
- **`JWT_SECRET must be set`.** The production compose file requires it. Create
  `.env` from `deploy/prod.env.example`.
