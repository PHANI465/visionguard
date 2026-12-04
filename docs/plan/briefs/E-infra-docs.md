# Brief E: Deployment, CI and documentation site (Cursor, wave 2)

**Worktree / branch:** `..\yCiC-wt\infra` on `feat/infra` (already created from `main`).
**Read first:** `AGENTS.md`, `docs/plan/01-PLAN.md`, `docs/plan/02-CONTRACTS.md`, `docs/plan/00-ANALYSIS.md` (decisions D1–D6), `docs/plan/03-DATA.md`.
**Goal:** anyone can clone the repo, run it locally on Windows or with Docker on Linux, trust CI, and learn the system from a real docs site.

## You own (edit only these)
`Dockerfile.backend`, `Dockerfile.frontend`, `.dockerignore`, `docker-compose.prod.yml`, `deploy/**` (nginx config etc.), `.github/**`, `mkdocs.yml`, `docs/**` **except** `docs/plan/**` and `docs/VisionGuard-spec.*`, `README.md`, `LICENSE`, `CONTRIBUTING.md`.
You may add a `docs` dependency group to `pyproject.toml` (list it in your report). Never edit `backend/**`, `frontend/**`, `scripts/**`, `tests/**`, or `docker-compose.yml` (dev infra, lead-owned).

## Fixed names the lead's backend will provide (stream D, being built in parallel on `main`)
Build against these. They exist on `main` when stream D lands; until then your CI jobs for them may fail. That is expected; don't stub them.

| Thing | Name |
|---|---|
| ASGI app | `backend.main:app` → `uvicorn backend.main:app --host 0.0.0.0 --port 8000` |
| Migrations | `alembic.ini` at repo root → `uv run alembic upgrade head` |
| Celery app | `backend.workers.celery_app:app` → `celery -A backend.workers.celery_app worker --pool=solo` and `... beat` |
| Health | `GET /healthz` (liveness), `GET /readyz` (db, redis, models) |
| OpenAPI | `GET /openapi.json`, Swagger at `/docs` |
| Model weights | `uv run python scripts/download_models.py` → `models/` |
| Env | see `.env.example` and `backend/config.py` (`DATABASE_URL`, `REDIS_URL`, `JWT_SECRET`, `CORS_ORIGINS`, ...) |

## Deliverables

### 1. Docker (production-style; the dev setup stays `docker-compose.yml` with infra only)
* `Dockerfile.backend`: multi-stage, `python:3.11-slim`, uv with a cache mount, `uv sync --frozen --extra ml --no-dev`, CPU-only torch (the lock already pins the CPU index), non-root user, `models/` and `data/` as volumes, `HEALTHCHECK` on `/healthz`. Runtime libraries OpenCV/MediaPipe need (`libgl1`, `libglib2.0-0`). Keep the image as small as reasonable and report the final size.
* `Dockerfile.frontend`: Node 20 build → `nginx:alpine` serving `dist/`. `deploy/nginx.conf` proxies `/api/`, `/ws/` (WebSocket upgrade headers, long read timeout), `/healthz`, `/readyz`, `/docs`, `/openapi.json` to the backend, with SPA fallback to `index.html`, gzip, and cache headers for hashed assets.
* `docker-compose.prod.yml`: `postgres:16-alpine`, `redis:7-alpine`, `migrate` (one-shot `alembic upgrade head`), `api`, `worker`, `beat`, `web` (nginx). Healthchecks plus `depends_on: condition: service_healthy`, named volumes, secrets via `.env`, only `web` published (port 8080). Document that webcam sources don't work inside Docker (browser-camera, file and RTSP sources do).
* `.dockerignore` keeping images lean (no `.venv`, `node_modules`, `data/`, `models/`, `.git`).

### 2. GitHub Actions CI (`.github/workflows/ci.yml`)
* Trigger on push and pull_request. Concurrency group cancels superseded runs.
* **backend** job on ubuntu-latest: `astral-sh/setup-uv` with cache. `uv sync --extra ml --group dev`, then `ruff check`, `ruff format --check`, `mypy backend scripts`, and `pytest -m "not models and not camera" --cov=backend --cov-fail-under=85`, with Postgres 16 and Redis 7 **service containers**. Set `DATABASE_URL` to the service and also run the `integration` marker. Upload coverage XML as an artifact.
* **models** job: `workflow_dispatch` plus nightly schedule. Cache `models/` keyed on `scripts/download_models.py`'s hash, download, run `pytest -m models`. Sample videos aren't in git, so the scenario tests skip there. Say so in the job summary.
* **frontend** job: Node 20 with npm cache, `npm ci`, `lint`, `typecheck`, `test -- --run --coverage`, `build`. Upload `dist` as an artifact.
* **docker** job: build both images with `docker/build-push-action` (no push) and the GHA cache.
* **docs** job: `mkdocs build --strict`.
* `.github/dependabot.yml` (uv/pip, npm, github-actions, docker; weekly), plus a PR template that mirrors the Definition of Done in `01-PLAN.md`.

### 3. MkDocs site (`mkdocs.yml` + `docs/`, mkdocs-material)
Written for a developer new to the project. Every page must be accurate to the code on `main`: read the code, don't paraphrase the spec.
* `index.md`: what VisionGuard does, its limits, and a screenshot (reuse `docs/plan/reports/img/*` by copying it into `docs/assets/`).
* `getting-started.md`: Windows dev setup exactly as it works here: uv, `docker compose up -d` (Postgres on **55432**, Redis 6379), `.env`, model download, `alembic upgrade head`, run the API and the frontend, first-run admin. Plus a Linux/macOS variant.
* `architecture.md`: components and data flow. Draw the diagram with Mermaid: capture → perception (pose/face/objects) → fusion (114-dim features + Signals) → activity (heuristic/GRU) → anomaly (rules max + Ledoit-Wolf baseline + EMA + hysteresis) → EventBus → DB / Redis / WebSocket / webhooks. Include the threading model and backpressure (overlay dropped first).
* `pipeline/perception.md`, `pipeline/activity.md`, `pipeline/anomaly.md`: how each stage works and its key thresholds, citing the dataclass names in code.
* `rules.md`: rule-profile JSON reference. Generate the signal table from `backend/core/types.py: Signals` and the built-in profiles in `data/rules/` with a small `docs/hooks.py` MkDocs hook (or a script under `docs/`) so it never drifts. Explain `min_duration_s`, `cooldown_s`, thresholds and EMA.
* `api.md`: overview and auth flow, linking to `/docs`. `websocket.md`: both sockets, message examples, reconnect guidance. `webhooks.md`: payloads and **signature verification examples in Python and Node**.
* `deployment.md`: docker-compose.prod, env vars table (generate it from `backend/config.py: Settings` with the same hook), backups, upgrade/migrations, TLS via a reverse proxy.
* `privacy.md`: consent, retention, face blur, snapshots off by default, no emotion recognition (EU AI Act Art. 5(1)(f) note from `00-ANALYSIS.md`), and data subject deletion (`DELETE /sessions/{id}`).
* `troubleshooting.md`: the port 5433 vs 55432 conflict, OpenVINO/iGPU notes (the IGC `*.errors.txt` dumps), webcam permissions, `--pool=solo` on Windows, C: drive caches (the `UV_CACHE_DIR` etc. env vars).
* `README.md` (root): concise pitch, feature list, screenshot, a 5-command quickstart, links to the docs, a license note (**Ultralytics is AGPL-3.0**, see `00-ANALYSIS.md`; state the implication).

## Lead amendment 2026-12-04 (read before starting)
* Streams D, C2, A2 and B2 are all merged; your branch starts from that `main`. The fixed names above exist. Acceptance item 4 is not pending: do it.
* **Behind nginx:** the `api` service runs uvicorn with `--proxy-headers --forwarded-allow-ips="*"` (safe only because `api` is not published). Set `PUBLIC_BASE_URL` to the external URL (`http://localhost:8080` by default) and `CORS_ORIGINS` to match. Add both to the env table in `deployment.md`.
* **Models changed in A2:** the default object model is `yolov8s_480_int8` (OpenVINO IR at 480 px), and object recognition also needs CLIP ViT-B/32 ONNX in `models/clip/`. `scripts/download_models.py` produces all of them; it needs the `ml` extra (it uses `nncf` for the INT8 export). Images must **not** contain weights. Document both ways to fill the `models` volume: bind-mounting a host `models/` that was already downloaded, or a one-shot `download_models.py` run in the backend image. The **models** CI job caches the whole `models/` directory.
* **Don't touch the dev stack:** Postgres on 55432 and Redis on 6379 are in use by the lead's dev stack. Don't run `docker compose up` on `docker-compose.yml`, and don't start other containers on those ports. The prod compose publishes only 8080.
* **Machine limits:** 16 GB RAM and no GPU. Build one image at a time. Docker's disk is on E: (`E:\Docker\DockerDesktopWSL`), so building is allowed.
* `docs/plan/reports/` contains the A2/B2 results. `pipeline/perception.md` and `pipeline/activity.md` must describe the code as it is now: the CLIP region stage, the evidence hold, heuristic-v2, and the LOCO gate that keeps the GRU out unless it wins.

## Acceptance (the lead runs these)
1. `uv run mkdocs build --strict` passes with no warnings. The generated signal/env tables match the code.
2. `docker build -f Dockerfile.backend .` and `docker build -f Dockerfile.frontend .` succeed locally. Report the image sizes. Docker data must stay on E:. Check Docker Desktop's disk image location first; if it is on C:, stop and tell the human instead of building.
3. `actionlint` (or `uvx actionlint-py`) is clean on the workflows.
4. After stream D lands on `main`, run `docker compose -f docker-compose.prod.yml up -d` (rebase onto `main` first). `/readyz` reports ok through nginx on :8080, and the UI loads and logs in. If D hasn't landed when you finish items 1–3, finish everything else and note this item as pending in the report.
5. Report: `docs/plan/reports/E-infra-docs.md`.
