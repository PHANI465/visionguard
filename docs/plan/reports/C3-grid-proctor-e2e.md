# Stream C3 — Proctor grid + multi-person UI (feat/frontend)

**Status:** Part 1 (items 1–7) and Part 2 items 8–11 **complete on MSW mocks**. Playwright E2E, Lighthouse, and `c3-*.png` screenshots **not run** (heavy-job lock + B3 backend merge pending).

**Base:** `git merge --ff-only main` at `7802597` (W3 contracts).

## What was built

### Part 1 — Proctor grid

1. Server-ranked roster (`fetchActiveSessions`, `utils/ranking.ts`, `Roster.tsx`).
2. Stable order (5 s hold, HIGH jump, pin, `aria-live`).
3. WS only on visible tiles; `preview.mjpg?fps=2` on grid / `target_fps` when focused.
4. New-HIGH flash, title counter, opt-in sound (`useHighAlerts.ts`).
5. Camera ownership tied to creating session (`useCameraOwner`, unit-tested).
6. Keyboard nav + `KeyboardHelp` popover.
7. Rules JSON import/export with zod + inline 422 (`Settings.tsx`, `rulesProfileIo.ts`).

### Part 2 — Multi-person UI (mock-only until B3)

8. **Overlay** — per-`person_id` palette (`peopleVisual.ts`), label layer toggle, box-only, dashed `away`, phone icon (`OverlayCanvas.tsx`); W3 fields on overlay persons in `wsMessageSchema`.
9. **Live tile** — `PeopleStrip` chips (state + phone from overlay); `subject_mismatch` banner on tile + roster until acknowledged (`store/live.ts` person WS).
10. **Session Detail — People** — `GET /people` + `GET /phone-episodes`: swimlane, departures/away table, phone episodes, per-person totals; **Not tracked** when lists empty (`PeopleSection.tsx`, MSW fixtures on session index 2 / 5).
11. **Sessions list** — People count and phone time columns; client-side sort on current page (`Sessions.tsx`).

## Files (Part 2 highlights)

| Area | Paths |
|------|--------|
| Overlay | `components/OverlayCanvas.tsx`, `utils/peopleVisual.ts` |
| Live / strip | `components/PeopleStrip.tsx`, `store/live.ts`, `mocks/live.ts` |
| Detail | `components/PeopleSection.tsx`, `utils/peopleTimeline.ts`, `pages/SessionDetail.tsx` |
| List | `pages/Sessions.tsx`, `pages/sessionsSort.test.ts` |
| API | `api/endpoints.ts` (`usePeople`, `usePhoneEpisodes`) |
| Mocks | `mocks/data.ts` (`peopleBySession`, `phoneEpisodesBySession`, `multiPersonSessionId()`), `mocks/handlers.ts` |

## Deps added

None.

## Contract requests

None filed. Roster `subject_mismatch` uses per-session live stores (WS); there is no `Session.live` mismatch flag in 02-CONTRACTS — acceptable for grid-visible sessions; full roster without WS may not show mismatch until backend adds a poll field (optional future request).

## Deviations

- Part 2 verified **mock-only** (shaped per 02-CONTRACTS W3); re-verify against B3 when merged.
- E2E / Lighthouse deferred per work order.
- Vitest: `downloadText` / `downloadProfileJson` skip DOM anchor clicks when `import.meta.env.VITEST` to avoid jsdom navigation noise (Part 1 nit).
- No `docs/plan/reports/img/c3-*.png` in this slice.

## Tests / checks (2026-12-04, Windows)

From `frontend/frontend/`:

- `npm run lint` — pass  
- `npm run typecheck` — pass  
- `npm test -- --run` — **74 tests**, 17 files, all pass  
- `npm run build` — pass  
- `npm run coverage` — run before lead merge (Part 1 was ~90.7% lines / ~75.7% branches; re-run after Part 2)

## How to run

```powershell
cd ..\yCiC-wt\frontend\frontend
npm ci
npm run dev:mock
```

- Proctor grid: Monitor → proctor mode.  
- Multi-person detail: open `multiPersonSessionId()` session from History (mock session index 2).  
- Not tracked: mock session index 5.

## Commits

| Commit | Summary |
|--------|---------|
| `231fca1` … `c7c4aaa` | Part 1 (7 commits) |
| `378d9cf` | Part 1 report (initial) |
| `dad7b55` | Multi-person overlay |
| `5fa77d0` | People strip + subject mismatch |
| `0d8a7e5` | Session Detail People section |
| `f817131` | Sessions list columns + sort; Vitest download guard |

## Next (not started here)

- Heavy-job lock: `npm run e2e` + Lighthouse after B3 on `main`.
- Lead manual checks + screenshots for merge report.