# Stream C3 — Proctor grid + multi-person UI (feat/frontend)

**Status:** Parts 1–2 complete; B3 merged and verified on real backend E2E (except known tracker gap on `absent.mp4`). Lighthouse run. Screenshots in `docs/plan/reports/img/c3-*.png`.

## E2E (Playwright, real backend)

**Last run (2026-12-05):** `frontend/playwright-report/index.html` — **13 passed / 14 total** (~4.2 min).

| Scenario | Result |
|----------|--------|
| C2 auth, browser-camera, file-session, pages, roles | pass |
| Proctor grid ranking + stable order + keyboard + axe | pass |
| Camera ownership after reorder | pass |
| `second_person.mp4` P1/P2 (P2 ~24 s) | pass |
| `absent.mp4` one person, one departure, one return | **fail** (see below) |
| `phone.mp4` phone episode + interaction type | pass |
| Rules Download → Import round-trip | pass |

### Known E2E failure (Stream B — do not loosen assertions)

`absent.mp4` People departures table shows **2 rows** instead of 1. Per-person totals still show **1 person** and **1** departure count. Likely a **short-lived extra person track** in B3 tracking (same class of issue as brief). Assertion left strict intentionally.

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

- `docs/plan/reports/img/c3-grid-roster.png`
- `docs/plan/reports/img/c3-focused-tile.png`
- `docs/plan/reports/img/c3-people-section.png`
- `docs/plan/reports/img/c3-phone-episodes.png`

## Tests / checks (2026-12-05)

From `frontend/frontend/`:

| Check | Result |
|-------|--------|
| `npm run lint` / `typecheck` / `build` | pass |
| `npm test -- --run` | 75 pass |
| `npm run coverage` | 91.64% lines / 76.46% branches |
| `npm run check:api` (with backend) | pass |

## Part 2 vs real backend

Multi-person UI verified on **B3 backend** for `second_person`, phone episodes, and live proctor grid — no longer mock-only.

## Codex / clips cache note

`data/training/clips` under this worktree was not present; activity clips cache rebuild belongs to the intelligence worktree (`..\yCiC-wt\intelligence\data\training\clips`). Not modified here (stream C scope).

## Commits (this session)

See `git log` on `feat/frontend` after `e58597c` for E2E stabilization, global-setup admin bootstrap, Lighthouse script fixes, and this report.