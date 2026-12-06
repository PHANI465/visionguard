# Stream C3 — Proctor grid + multi-person UI (feat/frontend)

**Status:** Part 1–2 implemented; **B3 merged** (`git merge main` after coverage doc commit). Unit/lint/build **green**. **Playwright E2E, Lighthouse, and `c3-*.png` not executed** in this session (Docker Desktop engine unavailable; free RAM ~2.7–2.9 GiB, below the 3.5 GiB heavy-job floor).

**Base:** merge commit includes B3 multi-person tracking (`backend/tracking/**`, sample `people.csv` / `phone_episodes.csv`).

## What was built

### Part 1 — Proctor grid

1. Server-ranked roster (`fetchActiveSessions`, `utils/ranking.ts`, `Roster.tsx`).
2. Stable order (5 s hold, HIGH jump, pin, `aria-live`).
3. WS only on visible tiles; `preview.mjpg?fps=2` on grid / `target_fps` when focused.
4. New-HIGH flash, title counter, opt-in sound (`useHighAlerts.ts`).
5. Camera ownership tied to creating session (`useCameraOwner`, unit-tested).
6. Keyboard nav + `KeyboardHelp` popover.
7. Rules JSON import/export with zod + inline 422 (`Settings.tsx`, `rulesProfileIo.ts`).

### Part 2 — Multi-person UI

8. **Overlay** — per-`person_id` palette (`peopleVisual.ts`), label layer toggle, box-only, dashed `away`, phone icon (`OverlayCanvas.tsx`).
9. **Live tile** — `PeopleStrip` chips; `subject_mismatch` banner on tile + roster until acknowledged.
10. **Session Detail — People** — swimlane, departures/away table, phone episodes, per-person totals; **Not tracked** when lists empty (`PeopleSection.tsx`).
11. **Sessions list** — People count and phone time columns; client-side sort on current page (`Sessions.tsx`).

### Wave 3 E2E / Lighthouse (added, not run here)

- `frontend/e2e/proctor-grid.spec.ts` — grid ranking (`focused.mp4` + `phone.mp4`), stable order + keyboard focus + axe; camera ownership after reorder; people on `second_person.mp4` / `absent.mp4` / `phone.mp4`; rules Download → Import; extends C2 coverage via existing `e2e/*.spec.ts`.
- `frontend/e2e/helpers.ts` — shared session starters, API polls, rules round-trip, `c3-*.png` capture helper.
- `npm run lighthouse` → `frontend/scripts/run-lighthouse.mjs` (Playwright Chromium as `CHROME_PATH`, desktop preset, login + authenticated Monitor; HTML/JSON under `frontend/lighthouse-reports/`, git-ignored).
- `vite.config.ts` — `preview` proxy mirrors dev (API/WS for preview + Lighthouse).

## Deviations / nits fixed

- Removed `import.meta.env.VITEST` early-return from `downloadText` / `downloadProfileJson`; Vitest stubs `URL.createObjectURL`, `document.createElement`, and `anchor.click()` instead (`format.download.test.ts`, `rulesProfileIo.test.ts`).

## Contract requests

None filed.

## Tests / checks (2026-12-05, Windows)

From `frontend/frontend/` (no backend):

| Check | Result |
|-------|--------|
| `npm run lint` | pass |
| `npm run typecheck` | pass |
| `npm test -- --run` | **75 tests**, 18 files, pass |
| `npm run coverage` | **91.64% lines**, **76.46% branches** (gates ≥80% / ≥70%) |
| `npm run build` | pass |
| `npm run check:api` | **not run** (no API on :8000) |
| `npm run e2e` | **not run** — Postgres/Redis via `docker compose` failed (`dockerDesktopLinuxEngine` pipe missing); RAM &lt; 3.5 GiB |
| `npm run lighthouse` | **not run** (needs backend + `npm run preview`) |

**Heavy-job lock:** not acquired (prerequisites missing). When ready:

```powershell
$free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB
if ($free -lt 3.5) { throw "Need ≥3.5 GiB free RAM (have $([math]::Round($free,1)) GiB)" }
New-Item ..\yCiC-wt\HEAVY.lock -ItemType File -Value "C3 e2e+lighthouse $(Get-Date -Format o)" -ErrorAction Stop
try {
  cd ..\yCiC-wt\frontend
  docker compose up -d
  uv run uvicorn backend.main:app --port 8000   # stop when finished
  cd frontend
  $env:PLAYWRIGHT_BROWSERS_PATH='E:\.devcache\ms-playwright'
  npm run e2e
  npm run build; npm run preview               # :4173
  $env:CHROME_PATH = (npx playwright install chromium 2>$null; node -e "import('@playwright/test').then(m=>console.log(m.chromium.executablePath()))")
  npm run lighthouse
} finally { Remove-Item ..\yCiC-wt\HEAVY.lock -Force -ErrorAction SilentlyContinue }
```

E2E HTML report (when run): `frontend/playwright-report/index.html`.

**Lighthouse targets:** accessibility ≥ 95, best-practices ≥ 90 on both login and Monitor; report performance scores in this file after run.

**Screenshots:** `docs/plan/reports/img/c3-grid-roster.png`, `c3-focused-tile.png`, `c3-people-section.png`, `c3-phone-episodes.png` (written by passing `proctor-grid` E2E tests).

## Commits (this continuation)

| Commit | Summary |
|--------|---------|
| `35a1c4f` | Coverage numbers in report |
| merge `main` | B3 backend |
| `2c5ff22` | Download helpers + Vitest stubs |
| `8ed95ac` | Proctor E2E + Lighthouse script, preview proxy |

## Known limitations

- E2E people assertions are strict (e.g. `absent.mp4`: one person, one departure row, `departures === 1`). If the only failure is an extra short-lived person track, report it; do not loosen assertions (Stream B).