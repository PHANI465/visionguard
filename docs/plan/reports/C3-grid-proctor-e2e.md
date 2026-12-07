# Stream C3 — Proctor grid + multi-person UI (feat/frontend)

**Status:** Parts 1–2 complete; **`main` merged** through interval fix **`290985d`** (merge `a59e9b2` on `feat/frontend`). **14/14** real-backend E2E passing. Lighthouse run. Screenshots in `docs/plan/reports/img/c3-*.png`.

## E2E (Playwright, real backend)

**Latest run (2026-12-06, `HEAVY.lock`, backend restarted after merge):** `frontend/playwright-report/index.html` — **14 passed / 14 total** (~2.6 min).

| Scenario | Result |
|----------|--------|
| C2 auth, browser-camera, file-session, pages, roles | pass |
| Proctor grid ranking + stable order + keyboard + axe | pass |
| Camera ownership after reorder | pass |
| `second_person.mp4` P1/P2 (P2 ~24 s) | pass |
| `absent.mp4` one person, one departure, one return | pass |
| `phone.mp4` phone episode + interaction type | pass |
| Rules Download → Import round-trip | pass |

`absent.mp4` had failed earlier (departures table **2 rows**) because `GET /sessions/{id}/people` emitted a zero-length initial **`away`** interval; fixed on **`main`** in `290985d` (`backend/db/queries.py`). Assertions unchanged.

### E2E harness notes

- Fresh Postgres volume: `e2e/global-setup.ts` registers `admin` when `needs_admin`.
- `#rule-profile` used for Settings profile select (import radios also match “Profile” label).
- `stopActiveSessions` + cached API token + auth rate-limit retries reduce 429s during long suites.
- Copied `yolov8s_480_int8_openvino_model` from main repo `models/` when worktree export failed (NNCF/OpenVINO pin).

## Lighthouse (`npm run lighthouse`)

Against `vite preview` on **:4173** (proxy to API), Playwright Chromium as `CHROME_PATH`. Reports: `frontend/lighthouse-reports/` (git-ignored).

| Page | Performance | Accessibility | Best practices | SEO |
|------|-------------|---------------|----------------|-----|
| login | 83 | **100** | **96** | 91 |
| monitor (authenticated) | 83 | **100** | **96** | 91 |

Meets bar: accessibility ≥ 95, best-practices ≥ 90.

## Screenshots

- `docs/plan/reports/img/c3-people-section.png`

The e2e run also captures the grid roster, the focused tile and the phone episodes. Those show the sample clips, which are webcam recordings of real people, so they are written to the git-ignored `frontend/test-results/screenshots/` and not committed.

## Tests / checks (2026-12-05)

From `frontend/frontend/`:

| Check | Result |
|-------|--------|
| `npm run lint` / `typecheck` / `build` | pass |
| `npm test -- --run` | 75 pass |
| `npm run coverage` | 91.64% lines / 76.46% branches |
| `npm run check:api` (with backend) | pass |

## Part 2 vs real backend

Multi-person UI verified on **B3 backend** for `second_person`, phone episodes, absent departures, and live proctor grid — no longer mock-only.

## Codex / clips cache note

`data/training/clips` under this worktree was not present; activity clips cache rebuild belongs to the intelligence worktree (`..\yCiC-wt\intelligence\data\training\clips`). Not modified here (stream C scope).

## Commits (this session)

See `git log` on `feat/frontend` after `e58597c` for E2E stabilization, merges `4b5f5aa` / `a59e9b2`, and report updates through **14/14** E2E.