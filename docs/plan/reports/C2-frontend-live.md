# Stream C2 — Frontend on the real backend + Playwright E2E

## What was built

The W1 dashboard now runs end to end against the real FastAPI backend, real WebSockets and the real ML pipeline. Mocks remain only for unit tests and the opt-in demo (`npm run dev:mock`).

- **Dev proxy + mode switch** (`vite.config.ts`, `src/main.tsx`, `.env.example`, `.env.mock`): Vite proxies `/api`, `/ws` (ws: true), `/healthz`, `/readyz` → `http://localhost:8000`. `VITE_USE_MOCKS` defaults to false; MSW starts only when it is exactly `"true"` (`npm run dev:mock` uses `--mode mock`). No `VITE_WS_BASE` anywhere: the session socket prefers the API-returned `websocket_url`/`ingest_url` and otherwise derives from `window.location` (proxy/nginx safe).
- **Generated types** (`src/types/openapi.d.ts`, committed): `npm run gen:api` output; hand-written REST types in `src/types/api.ts` are now aliases to the generated schemas (`Session = SessionOut`, `SessionListItem = Session` per the accepted lead decision, `User`, `TokenResponse`, `WebhookCreated`, …). `npm run check:api` (`scripts/check-api.mjs`) regenerates to a temp file and fails on diff — **clean** against the running backend.
- **W1 workarounds removed**: Session Detail reads `Session.duration_s/focus_score/anomaly_count/max_severity` directly (report is only a fallback); Login uses `GET /auth/config` and shows "create admin" only when `needs_admin`; Analytics user picker/compare uses `GET /users/directory` (any role), while Settings Users stays on the admin `GET /users`.
- **Real-backend behaviours**, verified against the live server:
  - *Error envelope*: `errorCode()`/`errorMessage()` branch on `code` — `capacity` (wait-and-retry guidance), `source_error`, `unknown_profile`, `rate_limited` (honours `Retry-After`), and a dedicated 413 "file too large" message (unit-tested; the dev upload limit is too large to trip in E2E).
  - *Refresh rotation*: verified live — a refresh rotates, reusing the old token is rejected, and reuse revokes the whole family (the rotated token then also fails). The frontend single-flight refresh sharing one call across concurrent 401s is unit-tested.
  - *Session WS*: cached `status`+`activity` replay then live stream (seen in E2E), 20 s ping, close codes 4401/4403/4404 (unit-tested).
  - *Browser ingest*: `hello`→`ack`, `throttle` honoured, binary JPEG frames; closing ingest does not end the session (Stop does) — the fake-camera E2E processes real frames (`frames_processed` > 0).
  - *MJPEG preview* for server sources with token query, canvas-overlay fallback if the preview fails; *upload progress* + Range video playback (verified `206 Content-Range` on `/uploads/{id}/video?token=` and pin-seek in the detail page).
  - *Snapshots*: `SnapshotImage` fetches `snapshot_url` as a blob through the authenticated client (no contract request needed). In this dev environment `SAVE_FLAGGED_FRAMES=false`, so real events have `snapshot_url: null`; the blob path is covered by unit tests against MSW snapshots.
  - *Timeline*: the real API sends ISO datetimes where the W1 frontend type assumed seconds — this broke only against the real backend. `sessionsApi.timeline` now converts to seconds-since-start and the MSW mocks were changed to send the real ISO shape so unit tests guard it.
- **Playwright E2E** (`frontend/e2e/`, `playwright.config.ts`, `npm run e2e`): runs against the real backend + Vite dev server (`E2E_BASE_URL`, `E2E_USER`, `E2E_PASSWORD`). Chromium installed under `PLAYWRIGHT_BROWSERS_PATH=E:\.devcache\ms-playwright`. The fake-camera `.y4m` is generated in global setup from `data/sample_videos/focused.mp4` via the backend venv's OpenCV (`e2e/make-y4m.py`). Scenarios: wrong-password error; login→logout; upload `phone.mp4` → `exam_strict` file session → live activity + HIGH alert → detail timeline with a `phone_use` segment, events and report; browser-camera session with frames processed → stop; history filters + metadata search; analytics with data; rules editor save + reset of `exam_strict`; webhook create shows the secret once (then deletes it); viewer role matrix (no session creation, no admin settings). `@axe-core/playwright` runs on every page and fails on serious/critical.
- **Axe findings fixed in the app** (were invisible on mocks): white text on the high-severity red badge (black failed 4.5:1), Recharts wrappers made `inert` in addition to `aria-hidden` (`aria-hidden-focus`), timeline SVG role `img`→`group` (`nested-interactive`), toast button accessible name now contains its visible text.

## Files

All under `frontend/`: `vite.config.ts`, `.env.example`, `.env.mock`, `package.json`, `scripts/check-api.mjs`, `scripts/capture-screenshots.mjs`, `src/types/{api.ts,openapi.d.ts}`, `src/api/{client.ts,endpoints.ts}`, `src/hooks/useLiveSession.ts`, `src/components/{SnapshotImage.tsx,ui.tsx}`, `src/pages/{Login,Monitor,Sessions,SessionDetail,Analytics}.tsx`, `src/mocks/*` (real-shaped timelines, `/auth/config`, `/users/directory`), `playwright.config.ts`, `e2e/*`. Plus this report and `docs/plan/reports/img/c2-*.png`. No backend or contract files edited.

## Deps added

Dev only: `@playwright/test`, `@axe-core/playwright` (+ Chromium under `E:\.devcache\ms-playwright`).

## Contract requests

None new. The three W1 requests were accepted and are now used directly (see above). Two real-server behaviours initially looked like mismatches and are neither: the webhook SSRF guard rejects `hooks.example.com` because it does not resolve (E2E uses `example.com`), and snapshot URLs are simply absent while `SAVE_FLAGGED_FRAMES=false`.

## Tests / checks (2026-12-03, Windows, Node 24)

- `npm run lint` — pass · `npm run typecheck` — pass · `npm run build` — pass
- `npm test -- --run` — **42 tests, 6 files, all pass**; `npm run coverage` — **90.8% lines** (gates ≥80 lines / ≥70 branches unchanged)
- With the backend running: `npm run check:api` — clean (no diff)
- `npm run e2e` — **8 passed** (HTML report: `frontend/playwright-report/index.html`)
- Manual spot-checks: refresh-token rotation/reuse-revocation and `206` Range playback verified against the live server with the scripts described above.

## How to run

```powershell
cd ..\yCiC-wt\frontend
uv sync --extra ml --group dev
uv run alembic upgrade head
uv run uvicorn backend.main:app --port 8000     # terminal 1
cd frontend; npm ci
npm run dev                                      # http://localhost:5173 — log in: admin / admin-password-123
$env:PLAYWRIGHT_BROWSERS_PATH='E:\.devcache\ms-playwright'
$env:E2E_BASE_URL='http://localhost:5173'; $env:E2E_USER='admin'; $env:E2E_PASSWORD='admin-password-123'
npm run e2e
npm run dev:mock                                 # optional MSW demo, no backend needed
```

## Screenshots (real backend)

`docs/plan/reports/img/`: `c2-login.png`, `c2-monitor.png` (live tile, severity, alert ticker, frames streaming), `c2-session-detail.png` (timeline + events), `c2-sessions.png`, `c2-analytics.png`, `c2-settings.png` — regenerate with `npm run screenshots`.

![Monitor](img/c2-monitor.png)
![Session detail](img/c2-session-detail.png)
![Analytics](img/c2-analytics.png)

## Deviations / known limitations

- **Infra during this run:** Docker Desktop's engine died mid-run and would not restart, so the E2E evidence was produced with the same real backend backed by a local PostgreSQL 14 cluster on `localhost:55432` and Redis for Windows on `localhost:6379` (same URLs as compose; fresh DB, first-run admin registered as `admin`). No code depends on this; compose remains the documented path.
- The 413 path and concurrent-401 single-flight are unit-tested; the live rotation semantics were verified by API script (above), not through the browser.
- Lighthouse was still not run (no Lighthouse tooling here); axe serious/critical is enforced on every page in E2E instead. Route code-splitting from W1 is unchanged.
- MSW demo mode is unchanged in behaviour, but its timelines now send the real ISO shape, so it exercises the same conversion as production.
