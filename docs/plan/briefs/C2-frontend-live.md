# Brief C2: Frontend on the real backend + Playwright E2E (Cursor, wave 2)

**Worktree / branch:** `..\yCiC-wt\frontend` on `feat/frontend`. First run `git merge --ff-only main`: stream D (the backend) is merged on `main`.
**Read first:** `AGENTS.md`, your W1 report, `docs/plan/02-CONTRACTS.md` (three of your contract requests were accepted; see the "Lead decisions" section in `CONTRACT_REQUESTS.md`), `backend/api/schemas.py`, `backend/api/routers/ws.py`.
**Goal:** the dashboard works end to end against the real FastAPI backend, real WebSockets and the real ML pipeline. Mocks remain only for unit tests and an opt-in demo mode.

## Owned paths
`frontend/**` only. Backend bugs or contract mismatches go to `docs/plan/CONTRACT_REQUESTS.md` with a reproduction (request + response). Don't work around a backend bug silently.

## Running the backend (already verified by the lead)
```powershell
cd ..\yCiC-wt\frontend
uv sync --extra ml --group dev
uv run python scripts/download_models.py      # or copy models\*
uv run alembic upgrade head                   # dev DB on localhost:55432 (docker compose is already up)
uv run uvicorn backend.main:app --port 8000
```
The dev database may already contain an admin, created by the lead's smoke test: username `admin`, password `admin-password-123`. `GET /api/v1/auth/config` tells you whether first-run registration is open.

## Deliverables
1. **Dev proxy + mode switch.** Add a Vite `server.proxy` for `/api`, `/ws` (ws: true), `/healthz`, `/readyz` → `http://localhost:8000`. `VITE_USE_MOCKS` defaults to **false**. `npm run dev:mock` keeps the MSW demo. The WebSocket base URL derives from `window.location` (works behind the nginx config stream E is writing) instead of a hardcoded `VITE_WS_BASE`. Use the `websocket_url`/`ingest_url` returned by the API when present.
2. **Generated types.** Run `npm run gen:api` against the running backend and commit `src/types/openapi.d.ts`. Replace hand-written API types with aliases to the generated ones wherever shapes match. Add `npm run check:api`, which regenerates into a temp file and fails on diff; it needs the backend running and is used by the lead and in E2E.
3. **Remove the W1 workarounds** for the accepted contract requests: use `Session.duration_s/focus_score/anomaly_count/max_severity` directly, `GET /auth/config` for the first-run admin flow (show "create admin" only when `needs_admin`), and `GET /users/directory` for the analytics user picker.
4. **Real-backend behaviors** to verify and fix:
   * Token refresh rotation: a refresh token is single-use. Reusing one revokes the whole family, so concurrent 401s must share one refresh, which your single-flight already does. Verify it against the real server.
   * Error envelope `{detail, code}`: show `detail` and branch on `code` (`capacity`, `source_error`, `unknown_profile`, `rate_limited` with `Retry-After`).
   * Session WebSocket: the first messages are the cached `status` + `activity`, then a live stream. Close codes 4401/4403/4404. Ping every 20 s.
   * Browser ingest: `hello` → `ack`, honor `throttle`, binary JPEG frames. Closing the ingest socket does not end the session.
   * MJPEG preview (`/api/v1/sessions/{id}/preview.mjpg?token=`) for webcam/RTSP/file sources on the Monitor tile, with the canvas overlay as fallback.
   * Upload progress for large files, a 413 message, and video playback via `/uploads/{id}/video?token=` with seeking (Range).
   * Snapshot images via `snapshot_url` (they need the bearer token: fetch as a blob, or append `?token=` if you file a contract request for it).
5. **Playwright E2E** (`frontend/e2e/`, `npm run e2e`). It runs against the real backend + Vite dev server and needs `E2E_BASE_URL`, `E2E_USER`, `E2E_PASSWORD`. Install the browsers under `PLAYWRIGHT_BROWSERS_PATH` (already set to `E:\.devcache\ms-playwright`; never install to C:). Scenarios:
   * login → logout; a wrong password shows the error
   * upload `data/sample_videos/phone.mp4` → start a file session with `exam_strict` → the live view shows activity and a HIGH alert → session detail shows the timeline with a phone_use segment, events and the report
   * browser-camera session using Chromium's fake camera (`--use-fake-device-for-media-stream --use-file-for-fake-video-capture=<y4m>`; convert a sample clip to `.y4m` in a setup step) → frames are processed (status `frames_processed` > 0) → stop
   * history filters + search, analytics pages render with data, the rules editor saves and resets `exam_strict`, webhook create shows the secret once
   * the role matrix: a viewer cannot start sessions or see admin settings
6. **Lighthouse/a11y** (open from W1): run `@axe-core/playwright` on every page inside the E2E suite and fail on serious/critical violations.

## Acceptance (the lead runs these)
* `npm run lint`, `typecheck`, `test -- --run` (coverage gates unchanged), `build`: all green.
* With the backend running: `npm run check:api` is clean and `npm run e2e` is green (attach the HTML report path).
* Manual check by the lead: `npm run dev`, then log in, start a webcam session, and see the live skeleton overlay and alerts from the real pipeline.
* Report `docs/plan/reports/C2-frontend-live.md`, with screenshots of real-backend pages in `docs/plan/reports/img/c2-*.png`.
