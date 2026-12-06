# Stream C3 — Proctor grid + multi-person UI (feat/frontend)

**Status:** Parts 1–2 complete; **`main` merged** (B3 follow-up `b6c6ec7`, merge `4b5f5aa` on `feat/frontend`). Lighthouse run. Screenshots in `docs/plan/reports/img/c3-*.png`. Full E2E not re-run after B3 follow-up (see `absent.mp4`).

## E2E (Playwright, real backend)

**Last full suite (2026-12-05):** `frontend/playwright-report/index.html` — **13 passed / 14 total** (~4.2 min).

**After B3 follow-up merge (2026-12-06, backend restarted under `HEAVY.lock`):** re-ran only  
`npx playwright test e2e/proctor-grid.spec.ts -g "absent.mp4"` — **still fail** (departures table **2 rows**, expected **1**). Full suite **not** run (per plan when absent fails).

| Scenario | Result |
|----------|--------|
| C2 auth, browser-camera, file-session, pages, roles | pass |
| Proctor grid ranking + stable order + keyboard + axe | pass |
| Camera ownership after reorder | pass |
| `second_person.mp4` P1/P2 (P2 ~24 s) | pass |
| `absent.mp4` one person, one departure, one return | **fail** (see below) |
| `phone.mp4` phone episode + interaction type | pass |
| Rules Download → Import round-trip | pass |

### Known E2E failure (do not loosen assertions)

`absent.mp4` **Departures / returns** table shows **2 rows** instead of 1. **Per-person totals** still show **1 person** and **`departures: 1`**. Assertion left strict.

**Session (latest absent re-run):** `01a61158-8596-42dd-9240-fa03f7248bca` (`exam_name` = `E2E Absent`, started `2026-12-06T04:47:03Z`).

Contracts expose `GET /sessions/{id}/people` (summaries + intervals), not raw `person_events`. Rows below are from Postgres `person_events` for that session (same source the API aggregates):

| timestamp (UTC) | person_id | event | state | seat |
|-----------------|-----------|-------|-------|------|
| 2026-12-06T04:47:04.747106Z | 1 | appeared | away | — |
| 2026-12-06T04:47:04.747106Z | 1 | state_changed | present | 1 |
| 2026-12-06T04:47:04.747106Z | 1 | seat_changed | present | 1 |
| 2026-12-06T04:47:19.082939Z | 1 | left | absent | 1 |

`GET …/people` for that session: one person, `departures: 1`, but **three** intervals — zero-length **`away`** at first timestamp, then **`present`**, then **`absent`**. UI `departuresAndAwayRows` lists both non-present intervals → **2 table rows** (initial `away` + final `absent`). Likely **B / aggregation** (suppress zero-duration away or don’t emit `appeared` in `away` when immediately present), not an extra person track.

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

See `git log` on `feat/frontend` after `e58597c` for E2E stabilization, global-setup admin bootstrap, Lighthouse script fixes, merge `4b5f5aa` (B3 follow-up), and absent re-run notes in this report.