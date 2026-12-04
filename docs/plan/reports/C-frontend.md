# Stream C — Frontend report

## What was built

The complete VisionGuard dashboard (login + 5 pages) in `frontend/`, built against MSW mocks that implement `docs/plan/02-CONTRACTS.md` exactly. Flipping `VITE_USE_MOCKS=false` (and `VITE_API_BASE` / `VITE_WS_BASE`) points it at the live backend in wave 2; `npm run gen:api` is wired to regenerate types from `http://localhost:8000/openapi.json`.

- **Scaffold/API:** Vite + React 18 + TS (strict, `noUncheckedIndexedAccess`), Tailwind v4, React Router (code-split per route), TanStack Query v5, Zustand, axios, zod, Recharts, react-hook-form, date-fns, lucide-react. Axios client injects the bearer token and does **single-flight** `/auth/refresh` on 401 (retry once, then logout). Typed functions + query-key factory + hooks for every contract endpoint.
- **Mocks (`src/mocks/`):** stateful MSW handlers for every endpoint — seeded deterministic generator (mulberry32) with 40 sessions over 30 days, events, timelines, analytics consistent with sessions, 3 rule profiles, webhooks, 4 users (`admin/admin-password-123`, monitor, viewer, deactivated proctor). An MSW `ws` handler emits overlay/activity/status/anomaly at 5 Hz driving a humanoid skeleton that sways/reaches, with a high-severity anomaly every ~90 ticks.
- **Live:** `useLiveSession` (native WebSocket, exponential backoff 0.5 s→10 s + jitter, 20 s ping, zod-validated dispatch, close codes 4401/4403/4404, per-session Zustand stores, 200-anomaly ring buffer) and `useBrowserCamera` (getUserMedia → canvas → JPEG 0.7, longest side ≤ 960, `hello` first, honours `throttle`, stops tracks, permission-denied state). `OverlayCanvas` draws skeleton (`POSE_CONNECTIONS` mirrored from `backend/core/types.py`), face box + gaze arrow, labelled object boxes with letterbox/DPR math in `requestAnimationFrame` — no React re-render per message.
- **Pages:** Login (+ first-run create-admin), Monitor (consent-gated New Session dialog: browser/webcam/RTSP/file-upload-with-progress, profile, FPS, metadata; multi-camera grid 1×1/2×2/3×3, proctor sort by severity, severity gauge, calibration progress, alert ticker → event drawer, layer toggles, stop), Session History (server pagination, filters, debounced metadata search, sort, URL-synced params), Session Detail (summary cards, custom SVG timeline with brush-zoom/hover/anomaly pins + video seek, donut + table, events table with snapshots, notes PATCH, print report + CSV export), Analytics (filters, KPIs, pie, focus line, stacked anomaly bars, hour×weekday heatmap with accessible table, compare 2 sessions/users), Settings (rules editor with signal-typed values, sliders, thresholds, profile flags, reset/create/delete; webhooks with show-once secret, test, toggle, delete; camera defaults in localStorage; admin users; retention).
- **Quality:** light/dark themes (system default + toggle), skeleton/empty/error-with-retry states on every data view, toasts, role gating (route guard + hidden actions/tabs), WCAG 2.2 AA practices (labels, focus-visible, keyboard-reachable pins/tabs, chart tables, `aria-live` for high-severity alerts, `prefers-reduced-motion`, tabular numbers), responsive ≥768 px.

## Files

All under `frontend/` (`src/api`, `src/hooks`, `src/store`, `src/mocks`, `src/components`, `src/pages`, `src/utils`, `src/types`, `src/test`) — see git log on `feat/frontend` (commits per page). Plus this report, screenshots, and entries in `docs/plan/CONTRACT_REQUESTS.md`. No backend or contract files were edited.

## Deps added

Runtime: react, react-dom, react-router-dom, @tanstack/react-query, zustand, axios, zod, recharts, react-hook-form, date-fns, lucide-react, @radix-ui/react-dialog. Dev: vite, @vitejs/plugin-react, tailwindcss v4 (+ @tailwindcss/vite), typescript, vitest 3 + @vitest/coverage-v8, jsdom, Testing Library, msw 2, eslint 9 (typescript-eslint, react-hooks, jsx-a11y), prettier, openapi-typescript.

Deviation: shadcn/ui is a codegen pattern, not a package — UI primitives are hand-built in `src/components/ui.tsx` in that style on Radix Dialog, rather than vendoring generated shadcn files. Everything else follows the brief stack.

## Contract requests

Three entries appended to `docs/plan/CONTRACT_REQUESTS.md` (2026-12-03): single-session summary fields, a registration-availability flag, and a non-admin user directory for analytics compare. Each has a frontend workaround in place; none blocked work.

## Tests / checks (2026-12-03, Windows, Node 24)

- `npm run lint` — pass
- `npm run typecheck` — pass
- `npm test -- --run` — **38 tests, 6 files, all pass** (pages incl. loading/success/role gating, interactions for create/stop/compare/settings; hooks with fake timers/sockets; refresh single-flight; zod schemas; overlay math/drawing; timeline layout)
- `npm run coverage` — **90.7% lines** (gate ≥80% lines / ≥70% branches in `vite.config.ts`; functions 59.9% reported, not gated — JSX prop callbacks dominate that metric)
- `npm run build` — pass, per-route chunks (largest shared chunk is Recharts, lazy-loaded with Analytics/Detail)

## How to run

```powershell
cd frontend
npm ci
npm run dev   # http://localhost:5173 — log in: admin / admin-password-123
```

Start a mock live session from Monitor → New session (browser camera; granting or denying the camera both work — the mock WS skeleton/alerts keep streaming), browse Sessions/Analytics, edit rules in Settings.

## Screenshots

`docs/plan/reports/img/`: `login.png`, `monitor.png` (live skeleton + gauge), `sessions.png`, `session-detail.png`, `analytics.png`, `settings.png` — captured with headless Edge against the dev server on mocks.

![Monitor](img/monitor.png)
![Session detail](img/session-detail.png)
![Analytics](img/analytics.png)

## Known limitations

- Lighthouse was not run (no Chrome/Lighthouse tooling in this environment), so the ≥90 performance target on `/sessions` is unverified; route code-splitting and canvas-outside-React are in place to support it.
- The mock WS handler cannot read the session id from the MSW `ws` connection, so mock live messages carry a placeholder session id; the live store dispatches by socket, not by id, so behaviour is identical for the user. This disappears with the real backend.
- MSW mocks are in-memory: mutations (create/stop/notes/rules/users/webhooks) reset on page reload.
- Snapshot thumbnails in mocks are a 2-byte JPEG stub; real snapshots come from the backend endpoint.
- `gen:api` is wired but not run (no backend on :8000 yet); hand-written types in `src/types/api.ts` mirror the contract names for a clean wave-2 swap.
