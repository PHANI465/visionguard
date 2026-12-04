# VisionGuard execution plan

Lead: **Claude Code** (architecture, contracts, platform backend, integration, every review/merge).
Builders: **Codex** (Python ML pipeline), **Cursor CLI** (frontend, later E2E).
Decisions referenced as D#/C# are in `00-ANALYSIS.md`.

## Milestones

| Milestone | Definition of done |
|---|---|
| **M1 Core** | Webcam/browser/file/RTSP → pose + face/gaze + objects → fusion → activity (heuristic + trainable GRU) → anomaly (rules + baseline + EMA) → events → Postgres + WebSocket + webhooks → full 5-page dashboard. 3 rule profiles. Reports, analytics, auth/RBAC, retention. Tests green, CI green, `docker compose up` for infra, README + MkDocs. Runs at 5 FPS on this laptop at p95 ≤ 150 ms/frame. |
| **M2 Multi-person** | Multi-person tracking (YOLO person + ByteTrack), single-camera re-ID (OSNet), seat/absence timeline, phone-usage episodes + face-phone interaction type, security_strict + call_center profiles, multi-camera grid, proctor ranking view, Playwright E2E, custom YOLO fine-tune notebook. |
| **M3 Intelligence** | Audio branch (VAD + PANNs/YAMNet event classes + OpenL3/one-class-SVM anomaly), multi-modal late fusion with cross-modal confirmation, VLM second opinion via Claude API on flagged clips with auditable narratives, fatigue metrics (PERCLOS/EAR/MAR) surfaced in UI. |
| Out of scope | Micro-expressions/DISC (needs ≥60 FPS + EU AI Act), deception detection, speech transcription, RTMO/Triton (needs NVIDIA), MA-52 52-class micro-actions (no data). |

## Workstreams and ownership (directory ownership prevents merge conflicts)

| Stream | Agent | Owns (only these paths) | Brief |
|---|---|---|---|
| **W0 Foundation** | Claude | everything initially, then `backend/core/**` forever | — (done by lead) |
| **A Perception** | Codex chat #1 | `backend/capture/ backend/pose/ backend/gaze/ backend/objects/ backend/perception/ scripts/download_models.py scripts/benchmark_pipeline.py tests/test_capture/ tests/test_pose/ tests/test_gaze/ tests/test_objects/ tests/test_perception/` | `briefs/A-perception.md` |
| **B Intelligence** | Codex chat #2 | `backend/activity/ backend/anomaly/ backend/pipeline/ data/rules/ scripts/train_activity_model.py scripts/collect_training_data.py tests/test_activity/ tests/test_anomaly/ tests/test_pipeline/` | `briefs/B-intelligence.md` |
| **C Frontend** | Cursor CLI | `frontend/**` | `briefs/C-frontend.md` |
| **D Platform** | Claude | `backend/main.py backend/config.py backend/api/ backend/db/ backend/events/ backend/workers/ alembic.ini alembic/ docker-compose.yml docs/plan/ tests/test_api/ tests/test_events/ tests/test_db/` | `briefs/D-platform.md` |
| **E Infra + docs** (W2) | Cursor CLI | `Dockerfile.* .dockerignore docker-compose.prod.yml deploy/ .github/ mkdocs.yml docs/ (except docs/plan/ and the spec) README.md LICENSE CONTRIBUTING.md` | `briefs/E-infra-docs.md` |

**Shared contracts** live in `backend/core/` (pipeline dataclasses, feature schema, event/WS models, rule schema, protocols) and in `docs/plan/02-CONTRACTS.md` (REST + WS JSON). Only the lead edits them. If an agent needs a change, it appends a request to `docs/plan/CONTRACT_REQUESTS.md` and continues with a local adapter. The lead merges the request into the contracts.

**Shared files.** `pyproject.toml` dependencies: each agent may *add* deps it needs and must list them in its final report. The lead resolves conflicts at merge.

## Waves

```
W0  [Claude]  scaffold + contracts + AGENTS.md + worktrees          ← done in this session
W1  [Codex A] perception      [Codex B] intelligence      [Cursor C] frontend on mocks      [Claude D] platform
     (all four in parallel, each in its own git worktree / branch)
W2  [Claude]  merge A+B+D → live end-to-end on webcam; fix integration
     [Cursor C2] switch FE to generated OpenAPI types + live WS + browser-camera ingest
     [Codex A2] OpenVINO export, benchmark to p95 ≤150 ms; YOLO fine-tune script + notebook
     [Codex B2] labeled-data collector UX + GRU training/eval report on recorded data
W3  [Codex A3] fine-tune the phone detector on external data (briefs/A3-phone-detector.md), first
     [Claude D3] contract commit first (blocks B3/C3), then profiles/retention/docs (briefs/D3-profiles-retention-docs.md)
     [Codex B3] multi-person tracking, re-ID, seats, phone episodes (briefs/B3-multi-person.md), intelligence worktree
     [Cursor C3] proctor grid at scale, multi-person UI, E2E + Lighthouse (briefs/C3-grid-proctor-e2e.md)
     Merge order A3 → B3 → C3. Heavy jobs are serialized by ..\yCiC-wt\HEAVY.lock (see the briefs).
     (security_strict + call_center profiles and the fine-tune script already landed in B2/A2)
W4  M3 briefs: audio (Codex), VLM via Claude API (Claude), fusion + fatigue UI (Cursor)
```

## Git workflow

* `main` is protected by convention: **only the lead merges**.
* Worktrees (already created by W0):
  * `the repo root` → `main` (lead)
  * `..\yCiC-wt\perception` → `feat/perception` (Codex A)
  * `..\yCiC-wt\intelligence` → `feat/intelligence` (Codex B)
  * `..\yCiC-wt\frontend` → `feat/frontend` (Cursor C)
* Agents commit small, conventional commits on their branch (`feat(pose): …`). They never push and never touch `main`.
* When an agent finishes, the human tells the lead: "A is done". The lead reviews the branch diff, runs the tests, and merges or sends back fix-up notes.

## Definition of done (every brief)

1. All code paths listed in the brief are implemented: no `TODO`, `pass`, `NotImplementedError` or placeholder returns.
2. `uv run ruff check . && uv run ruff format --check . && uv run mypy backend` are clean for owned paths (frontend: `npm run lint && npm run typecheck && npm test`).
3. Tests: every public function is unit-tested. ≥85% line coverage on owned packages (model-loading glue excluded via `@pytest.mark.models`).
4. Real-model tests are marked `@pytest.mark.models` and pass locally after `scripts/download_models.py`.
5. Final report in `docs/plan/reports/<stream>.md`: what was built, deps added, deviations from the brief, contract requests, known limits, and how to run it.

## Things only the human can do (schedule these early)

1. Start **Docker Desktop** (Postgres runs on host port **55432** because the local Postgres 14 service uses 5433).
2. Record **3–5 short test videos** with the laptop webcam into `data/sample_videos/` (see the shot list in `briefs/A-perception.md`).
3. After W2: record **≥2 h of labeled sessions** with `scripts/collect_training_data.py` (yourself + 1–2 volunteers, with consent) so the GRU can be trained.
4. Create the GitHub repo when ready to publish (the spec suggests `PHANI465/visionguard`). The lead pushes only on request.
5. M3 only: an Anthropic API key for the VLM layer.
