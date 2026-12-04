# Brief C3: Proctor grid that works at scale, multi-person UI, E2E (Cursor, wave 3)

**Worktree / branch:** `..\yCiC-wt\frontend` on `feat/frontend`. **Start after the lead's contract commit `feat(core): W3 people and phone-episode contracts` is on `main`**, then run `git merge --ff-only main` (you are 17+ commits behind; stream E and the lead's fixes landed since C2).
**Read first:** `AGENTS.md`, your C2 report, `docs/plan/02-CONTRACTS.md` (new: `Session.live`, `preview.mjpg?fps=`, `GET /sessions/{id}/people`, `GET /sessions/{id}/phone-episodes`, WS `person` and `phone_episode` messages, `OverlayPerson.person_id/seat/state/phone`), `docs/plan/briefs/B3-multi-person.md` (what the backend will emit).
**Goal:** a proctor can watch many sessions at once and always sees the worst one first. Multi-person sessions show who is who, where they sit, when they left and how they used a phone.

## Owned paths
`frontend/**` only. Backend bugs and contract gaps go to `docs/plan/CONTRACT_REQUESTS.md` with a request and response that reproduce them. Don't work around them silently.

## What C2 left (the lead's review of `Monitor.tsx`, 2026-12-04)
1. **The proctor sort is stale.** `useMemo([data, proctor])` reads `liveStoreFor(id).getState()` once, so the order never changes as live severity changes.
2. **Ranking only sees mounted tiles.** A session outside the visible grid never opens its WS, so its store is empty and it ranks as severity 0. A HIGH on session 10 is invisible.
3. **No paging.** `page_size: 20` silently caps the active list, and the grid shows only `slice(0, grid)`.
4. **The camera follows the tile index.** `enableCamera={i === 0}` streams this browser's camera into whichever session sorts first. Reordering or proctor mode moves the operator's camera into another student's session. The camera must belong to the browser session this tab created, never to a position.
5. Lighthouse was never run. Axe is enforced, but performance and best-practices are unmeasured.

## Deliverables

### Part 1: proctor grid (can start immediately; uses `Session.live`, which ships in the contract commit)
1. **Server-ranked roster.** Poll the active sessions (`status=active`, all pages) every 2–3 s and rank all of them by `live.level` → `live.severity` → `anomaly_count` → `max_severity`.
   * A roster panel lists **every** active session: student metadata (`student_id`/`exam_name` when present), level badge, current activity, people count, anomaly count and connection state. Clicking an entry focuses it.
   * The grid (1×1 / 2×2 / 3×3) shows the top N with "page n of m" for the rest.
2. **Stable order.** A tile moves only when its new rank has held for ≥ 5 s, except that a session entering HIGH jumps to the top immediately. Proctors can pin a tile; pinned tiles keep their slot. Order changes are announced politely (`aria-live`), never as focus moves.
3. **Only visible tiles hold a session WebSocket.** Hidden sessions are tracked through the roster poll alone. Grid tiles request `preview.mjpg?fps=2`; the focused tile uses the session's `target_fps`.
4. **New-HIGH alert:** a visual flash on the tile and the roster row (none under `prefers-reduced-motion`), an opt-in sound (off by default, toggled in the header), and a `(n) VisionGuard` document-title counter until acknowledged.
5. **Camera ownership fix** (problem 4 above), with a unit test that reorders tiles and asserts the camera stays on its session.
6. **Keyboard:** arrow keys move between tiles, Enter focuses, Esc returns to the grid, `p` pins. Document the keys in a visible help popover.
7. **Rules editor import/export:** "Download JSON" (`GET /config/rules`) and "Import JSON" (validate with zod against the generated `RuleProfile` type, then `POST /config/profiles` or `PUT /config/rules`). Show server 422 messages inline.

### Part 2: multi-person UI (build on MSW mocks shaped exactly like 02-CONTRACTS until B3 merges, then verify against the real backend)
8. **Overlay:**
   * Each `person_id` gets a stable colour from a colour-blind-safe palette, used for skeleton and box.
   * Each person has a label chip, `P1` or `P2 · seat 2`.
   * Box-only people (`keypoints: []`) are drawn as boxes.
   * `away` is drawn dashed.
   * A phone icon shows the current `phone` interaction.
   * Add a layer toggle for labels.
9. **Live tile people strip:** one chip per person with state and phone. A `subject_mismatch` person event shows a persistent banner on the tile and the roster row until it is acknowledged.
10. **Session Detail, People section:**
    * a per-person presence swimlane (present/away/absent), aligned on the same time axis as the activity timeline;
    * a departures/returns table with away durations;
    * a phone-episodes table (start, end, duration, dominant interaction, per-type breakdown);
    * per-person totals.

    Old sessions with no people data show "Not tracked" instead of an empty chart.
11. **Sessions list:** people count and phone time columns, both sortable client-side on the current page.

## E2E (Playwright, real backend)
Follow the heavy-job lock (below). Never run more than **2** concurrent pipelines (`max_concurrent_sessions` is 4, but the laptop is the limit).
* **Grid ranking:** start file sessions on `focused.mp4` and `phone.mp4` (exam_strict) → proctor view ranks phone.mp4 first after its HIGH, and the order then holds for ≥ 5 s with no reshuffle → keyboard focus/unfocus works → axe passes on the grid, the roster and the focused view.
* **Camera ownership:** a browser-camera session plus a file session in proctor mode. After a reorder, `frames_processed` grows only on the browser session.
* **People (after B3 merges):**
  * `second_person.mp4`: detail shows P1 and P2, with P2 appearing near 24 s.
  * `absent.mp4`: exactly one person, one departure and one return.
  * `phone.mp4`: at least one phone episode with an interaction type.
* **Rules import/export:** round-trip `exam_strict` through Download → Import as a new profile → it appears in the profile list.
* All C2 scenarios stay green.

**Lighthouse:** add `npm run lighthouse`. It runs the Lighthouse CLI against `npm run preview` (login page and Monitor, authenticated via a stored token), using the Playwright Chromium in `E:\.devcache\ms-playwright` as `CHROME_PATH`, with the desktop preset. Required: accessibility ≥ 95 and best-practices ≥ 90; report performance. Keep the HTML reports out of git and put the scores in the report.

**Heavy-job lock (lead amendment, all W3 streams).** Heavy means `npm run e2e`, `npm run lighthouse`, or anything that starts the backend with the ML pipeline. Before one, create the lock atomically:
`New-Item ..\yCiC-wt\HEAVY.lock -ItemType File -Value "C3 <command> <ISO time>" -ErrorAction Stop`.
* If the lock exists and is under 3 h old, do non-heavy work (unit tests, MSW dev) and try later.
* Delete the lock afterwards, also on failure.
* Also require ≥ 5 GB free RAM (`(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB`) and no `docker build` or prod stack in `docker ps`.
* Stop the backend when you finish a run, so it doesn't sit holding 2–3 GB.

## Acceptance (the lead runs these)
* `npm run lint`, `typecheck`, `coverage` (gates unchanged: ≥ 80 lines / ≥ 70 branches) and `build`: all green.
* With the backend running: `npm run check:api` is clean and `npm run e2e` is green. Give the HTML report path.
* Lighthouse scores meet the bar above.
* Manual check by the lead:
  * two file sessions in proctor view: the worst ranks first, and the order is stable;
  * a webcam session stays on its own tile;
  * after B3, P1/P2 labels and the People section on `second_person.mp4`.
* Report `docs/plan/reports/C3-grid-proctor-e2e.md` with screenshots `docs/plan/reports/img/c3-*.png` (grid with roster, focused tile, People section, phone episodes). Mark any Part 2 item verified only on mocks as "mock-only" until B3 merges. Then finish it in the same chat against the real backend.
