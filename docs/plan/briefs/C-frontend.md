# Brief C: Frontend dashboard (Cursor CLI)

**Branch / worktree:** `feat/frontend` at `..\yCiC-wt\frontend`
**Goal:** the complete VisionGuard dashboard (5 pages + login), production quality, built now against **MSW mocks** that follow `docs/plan/02-CONTRACTS.md` exactly. In wave 2 it switches to the live backend by flipping one env var.
**Read first:** `AGENTS.md`, `docs/plan/02-CONTRACTS.md` (the source of truth), `docs/plan/00-ANALYSIS.md` C10–C12, spec section "Frontend Dashboard" in `docs/VisionGuard-spec.md`.

## You own

`frontend/**` only. Never edit backend files. If the contract is missing something you need, append to `docs/plan/CONTRACT_REQUESTS.md` and mock it.

## Stack (latest stable versions)

Vite + React 18 + TypeScript (`strict`, `noUncheckedIndexedAccess`) · Tailwind CSS + shadcn/ui (Radix) · React Router · TanStack Query v5 · Zustand · axios (with interceptors) · zod (validate every WS message and form) · Recharts · react-hook-form · date-fns · lucide-react · **native WebSocket** (no Socket.IO, C10) · Vitest + Testing Library + MSW 2 · ESLint (typescript-eslint, react-hooks, jsx-a11y) + Prettier · `openapi-typescript` script wired for wave 2: `npm run gen:api` → `src/types/openapi.d.ts` from `http://localhost:8000/openapi.json`.

## Architecture

* `src/api/`: axios client.
  * Bearer token from the auth store. On a 401, **single-flight** refresh via `/auth/refresh`, then retry once; if that fails, log out.
  * Typed functions for every endpoint in 02-CONTRACTS, plus React Query hooks with a key factory and correct cache invalidation.
* `src/types/`: TS types hand-written from 02-CONTRACTS (wave 2 replaces them with generated ones; keep names aligned to the schema names).
* `src/mocks/`: MSW handlers for **every** endpoint with realistic stateful fake data: a seeded generator with 40 sessions over 30 days, timelines, events, analytics consistent with sessions, rules, webhooks, users.
  * Also a **mock live WS server**: an MSW `ws` handler emitting activity/overlay/status/anomaly at 5 Hz, driving a synthetic skeleton that moves.
  * Enabled when `VITE_USE_MOCKS=true` (default in dev for now).
* `src/hooks/useLiveSession.ts`: connects to `/ws/session/{id}?token=`. Exponential backoff reconnect (0.5 s → 10 s, jitter), ping every 20 s. Parse each message with zod, then dispatch into a per-session Zustand store (latest status/activity/overlay, a ring buffer of the last 200 anomalies, the activity history for a live mini-timeline). Handle close codes 4401/4403/4404.
* `src/hooks/useBrowserCamera.ts`: `getUserMedia` → offscreen canvas → `toBlob('image/jpeg', 0.7)` with longest side ≤ 960 → binary send over `/ws/ingest/{id}` at `target_fps`. Send `hello` first and respect `throttle`. Stop tracks on unmount. Show a permission-denied state.
* `src/components/overlay/OverlayCanvas.tsx`: a canvas absolutely positioned over the `<video>`/`<img>`, drawn in `requestAnimationFrame` from the latest overlay message. Skeleton (mirror `POSE_CONNECTIONS` from `backend/core/types.py` into `src/utils/pose.ts`), face box + gaze arrow from yaw/pitch, labeled object boxes, letterbox-aware scaling (object-fit: contain math), DPR-aware. Toggles for each layer.

## Pages

1. **Login** `/login` (+ first-run "create admin" flow when register is allowed).
2. **Live Monitoring** `/monitor`:
   * "New session" dialog: source type, webcam index / RTSP URL / file upload with progress / browser camera; rules profile; target FPS; metadata key-values.
   * A **consent notice** before any camera starts.
   * Video area: browser camera → local `<video>` + OverlayCanvas; server sources → `<img src=preview.mjpg>` + OverlayCanvas off (the server draws).
   * Activity badge (green focused / yellow idle-ish / red anomaly-labels), **severity gauge 0–100** (updates live), baseline-calibration progress, FPS/latency chip, alert ticker (newest first, severity colors from 02-CONTRACTS, click → event detail drawer with snapshot), stop button.
   * **Multi-camera grid** 1×1 / 2×2 / 3×3 of active sessions, each tile with its own live hook. Proctor view: tiles sorted by current severity / anomaly count.
3. **Session Detail** `/sessions/:id`:
   * Summary cards (duration, focus %, anomaly count, max severity).
   * **Activity timeline**: a custom SVG stacked horizontal bar of segments, color per label, legend, hover tooltip, brush-zoom, red anomaly pins.
   * Clicking a pin selects the event and (for file sessions) seeks the `<video>` from `/uploads/{id}/video` to that time.
   * Activity breakdown donut; sortable/filterable events table with snapshot thumbnails; notes editor (PATCH); report export (print-friendly view + CSV of events).
   * Active sessions show live updates.
4. **Analytics** `/analytics`: date-range picker + user/profile filters; summary KPIs; activity breakdown pie; focus trend line; anomaly frequency stacked bars (low/medium/high); **hour×weekday heatmap** (custom grid, accessible table fallback); compare mode (pick 2 sessions or 2 users → side-by-side metrics + grouped bars).
5. **Session History** `/sessions`: server-side paginated table (date, duration, profile, focus score, anomaly count, status), filters (date range, status, min anomalies, metadata search with debounce), sort, URL-synced query params, row → detail.
6. **Settings** `/settings` (tabs; admin-only tabs hidden for others):
   * Rules profile editor: profile picker, per-rule enable toggle, severity + duration sliders, add/remove rule with signal dropdown from `/config/signals` and typed value input, thresholds, profile flags, reset built-in, create custom.
   * Webhooks: add (show the secret once with copy), test (show the result), toggle, delete.
   * Camera defaults (localStorage).
   * Users (invite/create, role change, deactivate).
   * Retention (days, snapshot toggle, blur toggle).

## Quality bar

* Design: a calm, dense, professional monitoring console. Light + dark theme (system default, toggle). Severity colors are used only for severity. Tabular numbers for metrics. Skeleton loaders, empty states and error states with retry on every data view. Toasts for mutations.
* Accessibility WCAG 2.2 AA: keyboard reachable everywhere, visible focus, labeled controls, chart data available as text/table, live region for new high-severity alerts, contrast ≥ 4.5:1, `prefers-reduced-motion` respected.
* Role-based UI: route guards + hidden actions per role (viewer/monitor/admin).
* Responsive: desktop and tablet (≥ 768 px).
* Performance: code-split per route. Overlay rendering must not re-render React per message (canvas + store subscription outside React render). Lighthouse performance ≥ 90 on `/sessions` in a production build.
* Tests:
  * Vitest + RTL + MSW for every page (loading/empty/error/success, role gating, key interactions).
  * Unit tests for `useLiveSession` (fake timers: reconnect/backoff/close codes), zod schemas, overlay scaling math, the timeline segment layout, the refresh-token single-flight logic and `useBrowserCamera` (mock media APIs).
  * ≥ 80% line coverage.
* `npm run lint`, `npm run typecheck`, `npm test -- --run` and `npm run build` all pass.

## Acceptance

`cd frontend && npm ci && npm run dev` shows the full app working on mocks: log in with `admin` / `admin-password-123`, start a mock live session with a moving skeleton and alerts, browse history/detail/analytics, edit rules. All checks green. Commit on `feat/frontend`. Write `docs/plan/reports/C-frontend.md` (including screenshots saved to `docs/plan/reports/img/`).
