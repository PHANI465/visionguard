# Stream C3 — Part 1: Proctor grid (feat/frontend)

**Status:** Part 1 complete. Part 2 (multi-person UI), Playwright E2E, and Lighthouse are **not** started in this branch slice.

**Base:** `git merge --ff-only main` at `7802597` (W3 contracts). Seven incremental commits on `feat/frontend` from `231fca1` through `c7c4aaa`.

## What was built (Part 1)

1. **Server-ranked roster** — `fetchActiveSessions` walks all active session pages (~2.5 s poll). Ranking uses `Session.live` → severity → anomaly_count → max_severity (`utils/ranking.ts`). Roster panel lists every active session; grid shows top N with paging.
2. **Stable order** — 5 s rank hold, immediate jump on new HIGH, pin slot, polite `aria-live` announcements (`utils/ranking.ts`, `Roster.tsx`, `Monitor.tsx`, `store/ui.ts`).
3. **WS and preview** — Live WebSockets only on visible grid tiles; MJPEG `preview.mjpg?fps=2` on grid, focused tile uses session `target_fps` (`endpoints.ts` `previewUrl`, `Monitor.tsx` `LiveTile`).
4. **New-HIGH alerts** — Tile/roster flash (respects `prefers-reduced-motion`), opt-in sound in header, document title `(n) VisionGuard` until acknowledged (`useHighAlerts.ts`, `index.css`, `Roster.tsx`).
5. **Camera ownership** — Browser camera binds to the session this tab created (`useCameraOwner` in sessionStorage), not grid index (`cameraEnabledFor` in `Monitor.tsx`; unit-tested reorder).
6. **Keyboard** — Arrow keys between tiles, Enter focus, Esc back to grid, `p` pin; `KeyboardHelp` popover in Monitor header (`monitorKeyboard.ts`, `KeyboardHelp.tsx`).
7. **Rules import/export** — Settings Rules tab: Download JSON (fresh `GET /config/rules`), Import JSON with zod (`ruleProfileSchema`), POST new profile or PUT current profile, inline FastAPI 422 field lines (`validationMessages`, `rulesProfileIo.ts`).

## Files touched (Part 1)

Under `frontend/src/`:

| Area | Paths |
|------|--------|
| API / poll | `api/endpoints.ts`, `api/endpoints.test.ts`, `api/client.ts`, `api/client.test.ts` |
| Types / zod | `types/api.ts`, `types/openapi.d.ts` (regenerated from backend OpenAPI) |
| Ranking / roster | `utils/ranking.ts`, `utils/ranking.test.ts`, `components/Roster.tsx` |
| Monitor / keyboard | `pages/Monitor.tsx`, `pages/monitor.test.tsx`, `pages/monitorKeyboard.ts`, `pages/monitorKeyboard.test.ts`, `components/KeyboardHelp.tsx` |
| Alerts / prefs | `hooks/useHighAlerts.ts`, `hooks/useHighAlerts.test.ts`, `store/ui.ts`, `index.css` |
| Rules I/O | `pages/Settings.tsx`, `utils/rulesProfileIo.ts`, `utils/rulesProfileIo.test.ts`, `pages/pages.test.tsx` |
| Mocks | `mocks/data.ts` (`live` on active sessions), `mocks/handlers.ts` (duplicate profile 422) |

## Deps added

None (zod and existing stack only).

## Contract requests

None filed. Part 1 uses shipped W3 `Session.live` and existing config rules endpoints only.

## Deviations from brief

- **Part 2** items 8–11 and **E2E / Lighthouse** (brief acceptance §69–71) deferred to a follow-up slice; heavy-job lock not taken for Playwright in this pass.
- **Coverage gates** were run for the report (`npm run coverage`: **90.66% lines**, **75.69% branches**); per-item acceptance used lint + typecheck + unit tests + build as requested in the work order.
- No Part 1 screenshots under `docs/plan/reports/img/c3-*.png` yet (brief screenshot list aligns with full C3 delivery including roster-focused manual checks).

## Tests / checks (2026-12-04, Windows)

From `frontend/` (package root `frontend/frontend/`):

- `npm run lint` — pass  
- `npm run typecheck` — pass  
- `npm test -- --run` — **61 tests**, 12 files, all pass  
- `npm run build` — pass  
- `npm run coverage` — lines/branches above gates (≥80% / ≥70%)

## How to run (Part 1 UI)

```powershell
cd ..\yCiC-wt\frontend\frontend
npm ci
npm run dev          # or dev:mock for MSW-only proctor grid
```

Proctor view: Monitor → enable proctor mode. Settings → Rules → Download / Import JSON.

## Commits (Part 1)

| Commit | Summary |
|--------|---------|
| `231fca1` | Server-ranked roster from `Session.live` |
| `36cd4f7` | Stable order, pin, aria-live |
| `3d7549b` | Grid preview fps; WS only on visible tiles |
| `b27f3b0` | New-HIGH flash, title counter, optional sound |
| `94759a0` | Camera tied to creating session |
| `2bde169` | Keyboard navigation and help popover |
| `c7c4aaa` | Rules JSON import/export with inline 422 |

## Known limitations (Part 1)

- Roster ranking depends on backend populating `Session.live` on active session list responses; MSW supplies representative `live` blobs.
- Import JSON uses client zod validation before POST/PUT; server may still reject edge cases — messages shown inline when the API returns FastAPI `detail` arrays.
- Multi-person overlay, people strip, Session Detail People section, and sessions list columns remain Part 2.