# Stream E report: deployment, CI and documentation site

**Branch:** `feat/infra`, rebased onto `main` at `7bc1bf8`. 10 commits plus this
report, 39 files, +5836 / −26. Nothing pushed, nothing merged.

All five acceptance items pass. The headline numbers: backend image **3.38 GB**,
web image **104 MB**, `mkdocs build --strict` clean, `actionlint` clean, and the
production stack serves `/readyz` → `{"status":"ok"}` with a working login
through nginx on `:8080`.

One thing needs the lead: `tests/test_api/test_auth_users.py::test_auth_rate_limit`
is flaky (it failed 1 of 3 full suite runs here), which will make the backend CI
job intermittently red. Diagnosis and a proposed fix are in
`CONTRACT_REQUESTS.md`; it is outside my paths and pinning a seed in CI would
hide the race rather than fix it.

## Acceptance

| # | Item | Result |
|---|---|---|
| 1 | `uv run mkdocs build --strict` clean, generated tables match the code | **Pass.** Zero warnings. The generated signal table was additionally compared byte-for-byte against the live `GET /api/v1/config/signals` of the running container: 26 signals, identical names and types. |
| 2 | Both `docker build`s succeed, sizes reported, Docker data on E: | **Pass.** Checked the disk image location first: `E:\Docker\DockerDesktopWSL\disk\docker_data.vhdx`, so building was allowed. Backend **3.38 GB**, web **104 MB**. Built one at a time. |
| 3 | `actionlint` clean | **Pass.** `uvx --from actionlint-py actionlint.exe` exits 0. Its `shellcheck` and `pyflakes` sub-rules were skipped locally because neither binary is on PATH, so they will run for the first time on a GitHub runner; the only multi-line shell in the workflow is the `models` job's `echo` block writing a job summary, and no step runs inline Python. |
| 4 | Prod stack up, `/readyz` ok through nginx on :8080, UI loads and logs in | **Pass.** Evidence below. |
| 5 | This report | Here. |

### Acceptance 4 in detail

```
docker compose -f docker-compose.prod.yml up -d
  postgres healthy -> redis healthy -> migrate exited 0 -> api healthy -> web started

GET  :8080/readyz   200 {"status":"ok","db":"ok","redis":"ok",
                         "models":{"pose":"ok","face":"ok","objects":"ok"}}
GET  :8080/          200 text/html, loads /assets/index-_Yi88irb.js
GET  :8080/sessions  200 text/html          (SPA fallback)
GET  :8080/assets/index-_Yi88irb.js  cache-control: max-age=31536000, public, immutable
GET  :8080/index.html                cache-control: no-store
GET  :8080/docs      200       GET :8080/openapi.json  200
POST :8080/api/v1/auth/register  201  role=admin        (first user bootstrap)
POST :8080/api/v1/auth/login     200  access_token
GET  :8080/api/v1/auth/me        200
GET  :8080/api/v1/config/profiles 200  5 built-ins seeded, exam_strict with 14 rules
WS   :8080/ws/session/{id}?token=bad      upgraded, closed 4401 "invalid token"
WS   :8080/ws/session/{missing}?token=ok  upgraded, closed 4404 "no such session"
```

The models volume was filled the documented way, by bind-mounting an
already-downloaded host `models/` (`deploy/models-host.yml`). The UI check was
done over HTTP rather than in a browser: `index.html`, the hashed bundle, the SPA
fallback, and the whole register → login → authenticated-read flow all went
through nginx. I did not drive a real browser session, so the camera path is
unverified by me (and cannot work in Docker anyway — `browser`, `file` and `rtsp`
sources are the Docker-supported ones).

The stack was then taken down with `down -v`, so the volumes and my test admin
account are gone; re-running acceptance 4 starts from registration again, which
is the documented flow. The lead's dev stack on 55432/6379 was never touched: I
ran no `docker compose` command against `docker-compose.yml`, and the prod stack
publishes only 8080.

## What I built

### 1. Production Docker

| File | Notes |
|---|---|
| `Dockerfile.backend` | Multi-stage on `python:3.11-slim`. Builder copies uv 0.9.26 from `ghcr.io/astral-sh/uv`, installs dependencies in their own layer via bind mounts (`uv sync --frozen --extra ml --no-dev --no-install-project`), then the project. Runtime stage gets `libgl1 libglib2.0-0 libgomp1 tini`, a non-root `visionguard` user (uid 10001), `VOLUME ["/app/models", "/app/data"]`, a Python `HEALTHCHECK` against `/healthz`, and `tini` as entrypoint. |
| `Dockerfile.frontend` | `node:20-alpine` + `npm ci` (with an npm cache mount) → `nginx:alpine`. No `VITE_API_BASE` is baked in, so one bundle works at any deployment URL. |
| `deploy/nginx.conf` | Keepalive upstream to `api:8000`; `/api/` and `/ws/` with buffering off and long read timeouts (300 s / 3600 s); `$connection_upgrade` map for WebSockets; `/assets/` immutable for a year and `index.html` `no-store`; SPA fallback; gzip; `client_max_body_size 2048m` to match `MAX_UPLOAD_MB`. |
| `docker-compose.prod.yml` | `postgres:16-alpine`, `redis:7-alpine`, one-shot `migrate`, `api`, `worker`, `beat`, `web`, plus an opt-in `models-init` under `profiles: ["setup"]`. Healthchecks with `depends_on: condition: service_healthy` / `service_completed_successfully`; named volumes `pgdata`, `redisdata`, `models`, `appdata`; only `web` publishes a port. |
| `.dockerignore` | Excludes `.git`, caches, `.venv`, `node_modules`, `models`, `docs`, `tests`, `.env*`. Keeps `README.md` (pyproject references it), `.env.example`, `data/rules/` and `deploy/` (the frontend image copies the nginx config from there). |
| `deploy/prod.env.example` | The production counterpart of `.env.example`. |
| `deploy/models-host.yml` | Bind-mounts a host `models/` instead of the named volume. |

Four decisions worth flagging, because each fixes a bug I hit:

- **The image carries the rule profiles at `/opt/visionguard/rules`**, and
  `RULES_DIR` points there. The `appdata` volume mounts at `/app/data`, which
  would otherwise shadow the image's `data/rules` and make
  `POST /config/profiles/{name}/reset` restore whatever was in the volume rather
  than what the image shipped.
- **No `env_file`.** Every container variable is set explicitly in the compose
  file with `${VAR:-default}` interpolation. The dev `.env` contains
  `DATABASE_URL=...localhost:55432...`, which inside the network is wrong and
  would be a confusing failure. `JWT_SECRET` uses `${JWT_SECRET:?...}` so the
  stack refuses to start without one.
- **The `models` volume is read-only for `api` and `worker`.** `models-init` is
  the only service with write access, which is why it exists.
- **nginx resolves `api:8000` once at startup**, so recreating the `api`
  container produces 502s until `web` is restarted. Documented in both
  `deployment.md` and `troubleshooting.md`; I kept the keepalive upstream rather
  than switching to a `resolver` + variable `proxy_pass`.

### 2. CI

`.github/workflows/ci.yml` — push (all branches), pull_request,
workflow_dispatch and a nightly schedule, with a cancel-in-progress concurrency
group. Jobs: **backend** (ruff, `ruff format --check`, `mypy backend scripts`,
`pytest -m "not models and not camera" --cov=backend --cov-fail-under=85` against
Postgres 16 and Redis 7 service containers, coverage XML uploaded), **models**
(dispatch and nightly only; caches `models/` keyed on
`hashFiles('scripts/download_models.py')`, downloads, runs `pytest -m models`,
and states in the job summary that scenario tests skip because sample clips are
not in git), **frontend** (Node 20 with npm cache; lint, typecheck, coverage,
build; `dist` uploaded), **docker** (both images via
`docker/build-push-action@v6` with `type=gha` cache, no push), **docs**
(`mkdocs build --strict`). Every job except `models` is gated with
`if: github.event_name != 'schedule'`.

Also `.github/dependabot.yml` (weekly: uv, npm in `/frontend`, github-actions,
docker — with mediapipe, ultralytics, openvino, nncf, torch and torchvision on
the ignore list, because exported IRs and checkpoints are tied to those
versions) and `.github/pull_request_template.md` mirroring the Definition of
Done from `01-PLAN.md`.

**The backend job's Postgres service publishes `55432:5432`.** That looks like it
contradicts the "don't use 55432" instruction, but that instruction is about this
machine: `tests/test_api/conftest.py` is lead-owned and hardcodes
`localhost:55432`, so on a GitHub runner the service has to be there for the
`integration` marker to run at all. Nothing was started on that port locally.

### 3. Documentation site

`mkdocs.yml` (Material, `exclude_docs` for `plan/` and the spec, strict
validation of links and anchors) plus 15 pages: `index`, `getting-started`,
`architecture`, `pipeline/{perception,activity,anomaly}`, `rules`, `api`,
`websocket`, `webhooks`, `deployment`, `privacy`, `troubleshooting`,
`contributing`, `license`. Six screenshots copied from `reports/img/` into
`docs/assets/`.

Every page was written from the code, not the spec. Specifically, per the Lead
amendment: `perception.md` describes the CLIP region stage, the lens proposals
and the 1 s evidence hold; `activity.md` describes heuristic-v2's decision
procedure and the LOCO gate that keeps the GRU out (59 % against 91 %);
`anomaly.md` describes the deviation cap, the frame-rate-corrected EMA and
severity hysteresis. The measured numbers come from the A2, B2, C2 and D reports
and are attributed as such.

**`docs/hooks.py` is the anti-drift mechanism.** A page writes a marker on its
own line and the hook substitutes a table generated from the code:

| Marker | Source |
|---|---|
| `<!-- generated: signals -->` | `dataclasses.fields(Signals)`, typed the same way `backend/api/routers/config.py` types them |
| `<!-- generated: activity-labels -->` | `ActivityLabel` |
| `<!-- generated: profiles -->` | `data/rules/*.json` through `RuleProfile` |
| `<!-- generated: profile-rules -->` | every rule of every built-in profile |
| `<!-- generated: settings -->` | `Settings.model_fields`, grouped by the `# ---` section comments in `config.py` |
| `<!-- generated: feature-schema -->` | `FEATURE_SCHEMA`, `FEATURE_DIM`, `BASELINE_SLOTS` |

Prose descriptions live in dictionaries in the hook. Anything the code defines
but the hook has no description for logs a warning under the `mkdocs` logger,
which `--strict` turns into a build failure. Add a setting or a signal without
documenting it and the docs job goes red — that is the point.

### 4. Root files

`README.md` (pitch, measured numbers, five-command quickstart, limits stated up
front, the Ultralytics AGPL implication), `CONTRIBUTING.md` (checks, the
conventions that are correctness rules, recipes for adding a rule, a signal or a
setting), and `LICENSE` — the verbatim AGPL-3.0 text from gnu.org.

## Test and check numbers

Run locally on `feat/infra` after rebasing, with `uv sync --extra ml --group dev --group docs`:

| Check | Result |
|---|---|
| `ruff check .` | clean (169 files) |
| `ruff format --check .` | clean |
| `mypy backend scripts` | clean, 82 source files |
| `pytest -m "not models and not camera" --cov=backend --cov-fail-under=85` | **157 passed**, 25 deselected, coverage **97.07 %** (gate 85 %). One run in three failed on the flaky rate-limit test described below; `-p no:randomly` passes every time. |
| `npm run lint` | clean |
| `npm run typecheck` | clean |
| `npm run coverage` | **42 passed**, lines/statements **90.77 %**, branches 75.69 % (thresholds 80/70/80) |
| `npm run build` | clean, largest chunk 400 kB (`PieChart`), main bundle 370 kB |
| `uv run mkdocs build --strict` | clean, 0 warnings |
| `actionlint` | clean |

I wrote no backend or frontend code, so these numbers are the project's, not
mine; I ran them to confirm the CI jobs I wrote reflect a suite that actually
passes. My own code is `docs/hooks.py`, exercised by every `mkdocs build`: a
missing description or an unknown marker fails the build, and I verified its
signal table against the live API.

## Dependencies added

```toml
[dependency-groups]
docs = [
  "mkdocs>=1.6",
  "mkdocs-material>=9.5",
]
```

Not a default group — `uv sync --group docs` or `uv run --group docs mkdocs`.
`uv.lock` was updated accordingly (+305 lines: mkdocs, mkdocs-material and their
tree). This is the only change to `pyproject.toml`.

## Deviations from the brief

1. **Frontend CI runs `npm run coverage`, not `npm test -- --run --coverage`.**
   The flags are dropped in some shells — verified here: the same command
   produces no coverage report and silently skips the thresholds in
   `vite.config.ts`, while `npm run coverage` enforces them. Same intent, no
   dependence on argument forwarding.
2. **Two extra files in `deploy/`.** `prod.env.example` (so nobody copies the
   dev `.env.example` into production) and `models-host.yml`. `deployment.md`
   originally told the reader to write a `docker-compose.override.yml`; that is a
   trap, because Compose merges that filename into *every* `docker compose`
   command in the directory, including the lead's dev stack. Shipping an
   explicitly named file that must be passed with `-f` removes the trap.
3. **The backend CI Postgres service publishes 55432**, as explained above.
4. **`mypy backend scripts`** rather than `mypy backend`: the brief's CI section
   asks for both, `AGENTS.md` lists only `backend`. I followed the brief, and it
   passes.
5. **No `.gitignore` change, so `site/` is untracked clutter.** `mkdocs build`
   writes `site/`, `.gitignore` is not mine to edit, and I did not want to spend
   a contract request on one line. I added `site/` to
   `.git/info/exclude` in this worktree. **Lead: please add `site/` to
   `.gitignore`.**

## Contract requests

One, appended to `docs/plan/CONTRACT_REQUESTS.md`:

**`test_auth_rate_limit` is flaky, so CI will be flaky.** The limiter in
`backend/api/deps.py` keys its counter on a wall-clock bucket
(`int(time.time() // 60)`). The test issues 12 auth requests and asserts the
twelfth is a 429; bcrypt makes that sequence take several seconds, so when it
straddles a minute boundary the counter resets and the last login returns 401.
Observed: 1 failure in 3 full-suite runs, 0 failures with `-p no:randomly` or
when the file runs alone. Proposed fix: pin the bucket in the test, or give
`_hit` a sliding window anchored at the first hit (which also removes the
user-visible artefact that a client gets 2× the limit across a boundary). I have
no workaround available — `tests/**` and `backend/**` are outside my paths, and
adding `-p no:randomly` to CI would hide the race.

## How to run

```powershell
# Docs
uv sync --group docs
uv run mkdocs serve                      # http://127.0.0.1:8000
uv run mkdocs build --strict

# Workflows
uvx --from actionlint-py actionlint.exe

# Production stack (publishes 8080 only; needs JWT_SECRET in .env)
cp deploy/prod.env.example .env
docker compose -f docker-compose.prod.yml build web
docker compose -f docker-compose.prod.yml build api          # one at a time on 16 GB
docker compose -f docker-compose.prod.yml -f deploy/models-host.yml up -d
curl http://localhost:8080/readyz
docker compose -f docker-compose.prod.yml -f deploy/models-host.yml down -v
```

Without `deploy/models-host.yml`, fill the named volume once with
`docker compose -f docker-compose.prod.yml --profile setup run --rm models-init`.
Pass the same `-f` flags to every command for a stack, or Compose will recreate
containers against different volumes.

## Known limitations

- **Webcam sources cannot work in Docker.** The containers have no `/dev/video*`.
  `browser`, `file` and `rtsp` do work. Stated in `deployment.md` and
  `troubleshooting.md`.
- **The backend image is 3.38 GB**, 2.1 GB of which is `/opt/venv`: PyTorch CPU,
  OpenVINO, MediaPipe, ONNX Runtime, OpenCV and nncf. I pruned `torch/include`,
  `torch/test`, static libraries and bytecode caches, and deliberately stopped
  there — deleting things like `numpy/testing` saves a little and breaks public
  API. Dropping below roughly 2 GB needs a packaging decision: `nncf` and
  `ultralytics` are only needed to *export* models, not to run inference, so a
  separate export image would be the real fix.
- **One API process owns its pipelines**, so multiple API replicas need sticky
  routing per session. Explained in `deployment.md#scaling-and-its-limits`; no
  routing layer is provided.
- **`npm ci` in the frontend image warns `EBADENGINE`** for
  `@axe-core/playwright`, which wants Node ≥ 22.12. It is a warning, the package
  is not used in the build, and I kept Node 20 as the brief specifies.
- **No TLS in the stack.** `deployment.md` explains terminating it in front of
  `web` and why browser camera capture needs a secure origin, but shipping a
  certificate story (hostnames, ACME, renewal) is a deployment decision, not a
  default.
- **No image publishing.** The `docker` CI job builds and throws away. Pushing
  needs a registry, credentials and a tagging policy, and the images contain no
  weights, so there is nothing to publish until someone chooses a registry.
- **The docs describe one `main`.** Pages cite thresholds by dataclass name
  rather than value wherever the value could move, and every reference table is
  generated, but the prose still has to be re-read when a pipeline stage changes
  shape.
