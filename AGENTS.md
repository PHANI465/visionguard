# VisionGuard: agent instructions

Real-time video activity monitoring + anomaly detection. Python 3.11 / FastAPI / MediaPipe / YOLO (OpenVINO, CPU) / Postgres / Redis backend; React + TypeScript dashboard.
Spec: `docs/VisionGuard-spec.md`. **Lead decisions override the spec:** `docs/plan/00-ANALYSIS.md`. Plan: `docs/plan/01-PLAN.md`. API/WS contract: `docs/plan/02-CONTRACTS.md`.

## Ground rules
1. **Stay in your brief's owned paths** (`docs/plan/briefs/<X>.md` → "You own"). Never edit `backend/core/**`, `docs/plan/0*.md`, or another stream's paths.
2. **Contracts are fixed.** `backend/core/` (types, features, events, rules, protocols, testing) is owned by the lead. If you need a change, append a dated entry to `docs/plan/CONTRACT_REQUESTS.md` (what, why, proposed diff), work around it locally, and keep going. Don't block.
3. **No stubs.** No `TODO`, `pass`-only bodies, `NotImplementedError`, fake returns, or skipped tests to get green. If something truly can't be done, say so in your report.
4. **Don't weaken checks.** No `# type: ignore`/`noqa`/`eslint-disable` without a one-line justification comment. No lowering coverage or thresholds.
5. Git: work only on your branch in your worktree; small conventional commits (`feat(pose): ...`, `test(anomaly): ...`). **Never push, never merge, never touch `main`.**
6. When done, write `docs/plan/reports/<stream>.md`: what you built, files, deps added, deviations from brief + why, contract requests, test/coverage numbers, how to run, known limitations.

## Environment (Windows 11, no NVIDIA GPU)
* Shell is PowerShell. Python env via **uv**: `uv sync --extra ml --group dev`, run things with `uv run ...`.
* CPU-only inference: MediaPipe Tasks (CPU) + Ultralytics YOLO exported to **OpenVINO**. Never assume CUDA.
* Infra: `docker compose up -d` → Postgres on **localhost:55432** (local PG14 service uses 5433), Redis on 6379.
* Model weights go in `models/` (git-ignored) via `uv run python scripts/download_models.py`.

## Commands
* Backend checks: `uv run ruff check . ; uv run ruff format --check . ; uv run mypy backend ; uv run pytest`
* Real-model tests: `uv run pytest -m models`; DB tests: `-m integration`; webcam: `-m camera`
* Frontend (in `frontend/`): `npm run lint ; npm run typecheck ; npm test -- --run ; npm run build`

## Conventions
* Coordinates normalized 0..1, angles in degrees, timestamps epoch seconds (pipeline) / ISO-8601 UTC (API). See the `backend/core/types.py` docstring.
* **Pipeline durations use frame timestamps, never wall-clock time.**
* Thresholds live in named frozen dataclasses or `Settings`, never as inline magic numbers.
* Logging: `structlog`, no `print` outside `scripts/`.
* Type hints everywhere; mypy strict.
