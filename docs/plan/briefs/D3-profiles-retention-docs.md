# Brief D3: W3 contracts, profiles, retention, docs, merges (Claude, lead, wave 3)

**Branch:** `main` (the lead merges its own work directly, after tests).
**Goal:** land the M2 contracts first so B3 and C3 can start. Then make profiles auditable, make retention actually run everywhere, and bring the docs site up to M2. Finally merge A3 → B3 → C3 and publish the W3 baseline.
**Heavy-job lock** applies to the lead too: `..\yCiC-wt\HEAVY.lock` (see B3/C3). Don't run the prod stack or `docker build` while an agent's lock is held.

## Part 1: contract commit (blocks B3 and C3; do this first)
One commit, `feat(core): W3 people and phone-episode contracts`:
* **`backend/core/types.py`**:
  * `PresenceState` (`present|away|absent`) and `PhoneInteraction` (`calling|texting|browsing|holding`).
  * `TrackedPerson {person_id: int, bbox: BBox, track_id: int|None, seat: int|None, state: PresenceState, is_primary: bool, pose_index: int|None, phone: PhoneInteraction|None}`.
  * `FusedFeatures.people: list[TrackedPerson] = []`.
  * `Signals.subject_mismatch: bool = False` and `Signals.phone_interaction: str = "none"`.
  * The feature vector is unchanged (no schema bump, the GRU is untouched).
* **`backend/core/events.py`**:
  * `PersonEvent` (`type="person"`, `person_id`, `event: appeared|state_changed|left|returned|seat_changed|subject_mismatch`, `state` (presence after the event), `seat`, `previous_seat`, `absent_s`, `is_primary`, `frame_number`). No `left` at session end; open intervals close at the session end.
  * `PhoneEpisodeEvent` (`type="phone_episode"`, `episode_id`, `person_id`, `event: started|ended`, `started_at`, `ended_at`, `duration_s`, `interaction`, `interaction_seconds`, `frame_number`).
  * `OverlayPerson` gains `person_id`, `seat`, `state` and `phone`; `keypoints` may be `[]`.
  * Add both new events to `VGEvent` and to `WEBHOOK_EVENT_TYPES`.
* **`backend/config.py`**: `people_tracking_enabled: bool = True`, `max_tracked_people: int = 6`. (`retention_scheduler` lands in Part 3 with its implementation, so no setting is inert.)
* **DB migration 0002**:
  * `person_events` (session FK cascade, person_id, event, state, seat, previous_seat, absent_s, is_primary, timestamp, frame_number; index (session_id, person_id, timestamp));
  * `phone_episodes` (id = episode_id, session FK cascade, person_id, started_at, ended_at, duration_s, interaction, interaction_seconds JSONB; upserted on `ended`);
  * `sessions.profile_snapshot JSONB`.
  * `DbWriter` persists both events.
* **API** (`schemas.py`, routers, `queries.py`):
  * `GET /sessions/{id}/people` → `{people: [{person_id, label, seat, is_primary, first_seen, last_seen, present_s, away_s, absent_s, departures, phone_s, phone_episodes}], intervals: [{person_id, state, start, end}]}`. Intervals are derived from `person_events` the way the timeline is derived from `activity_logs`.
  * `GET /sessions/{id}/phone-episodes` (paginated, filter `person_id`).
  * `SessionSummary` gains `people_count`, `phone_seconds` and `phone_episode_count`.
  * `Session.live: {state, level, severity, activity, people, fps} | null` from the manager's runner stats (active sessions in this API process; null otherwise).
  * `preview.mjpg?fps=` (0.5–30, capped at target_fps).
  * `GET /sessions/{id}/profile` returns the snapshot.
  * Old sessions return empty people/episodes, not 404.
* **`02-CONTRACTS.md`**: a "People and phone episodes" section, the new WS messages, `Session.live`, preview fps and the profile snapshot.
* **Ground truth** (`data/sample_videos/people.csv`, `phone_episodes.csv`; format in `03-DATA.md`): label it from 1 s contact sheets for the 8 existing clips.
* Tests for all of the above (integration marker for DB, fakeredis for WS). `npm run gen:api` is C3's job; leave a note in the commit body.

Then hand out B3 and C3 and update `MEMORY.md`.

## Part 2: profiles
1. **Snapshot at session start.** Store the full `RuleProfile` JSON the session ran with in `sessions.profile_snapshot`. Editing or deleting `exam_strict` mid-exam must not change what a past session's events mean. Session Detail can show it later (C4 or polish).
2. **Review B3's rule proposals** (`subject_changed` in exam_strict and security_strict; `phone_interaction` rules for workspace_balanced and self_track). Accept or reject each with a reason in `CONTRACT_REQUESTS.md` "Lead decisions".
3. **Profile validation stays strict:** a rule naming an unknown signal, or a string op on a bool, is a 422. Add tests for the two new signals.

## Part 3: retention that actually runs
Today only Celery beat triggers `purge_expired`, and native dev runs uvicorn alone, so **dev never purges**.
1. **In-process scheduler**: add `retention_scheduler: Literal["in_process", "celery", "off"] = "in_process"` to `Settings` (the prod compose sets `celery`). With `in_process`, a lifespan task runs the purge daily at `Schedule.retention_hour_utc`, and once at startup if the last purge is more than 24 h old. A Redis lock (`SET NX EX`) guarantees one run per day across processes and alongside beat.
2. **Purge status and dry-run:**
   * `GET /config/retention` gains `last_purge_at` and `last_purged_sessions` (read-only, stored in `app_settings`).
   * `POST /config/retention/purge?dry_run=true` (admin) returns what would be deleted (sessions, uploads, snapshot bytes).
   * The real run reuses the same code path and returns the same shape.
3. **New tables purge by cascade.** Add a test that seeds person events and episodes and checks they are gone after the purge.
4. **Privacy test:** no table, event model or WS message carries an appearance embedding. Assert the event models' field names against an allowlist, so a future field needs a deliberate change.

## Part 4: docs (stream E is done; the lead owns `docs/**` from W3)
* New page `docs/pipeline/people.md`: tracking, re-ID embedder and license, seats and presence, the primary-subject rule, phone episodes and FPI types, and the limits.
* Update `api.md` and `websocket.md` (the new endpoints and messages), `webhooks.md` (new event types), `rules.md` (the two new signals, the `subject_changed` rule), `privacy.md` (in-memory embeddings, no face recognition, retention scheduler, dry-run), `deployment.md` (`RETENTION_SCHEDULER`) and `troubleshooting.md`.
* `docs/hooks.py`: descriptions for the new signals and settings, so `mkdocs build --strict` stays green.
* README: the M2 feature list and measured numbers from B3/C3.
* `00-ANALYSIS.md`: new decisions **D7** (re-ID embedder, licensing and the no-biometric-storage rule) and **D8** (primary subject by identity; `subject_mismatch` semantics).

## Part 5: infra leftovers
* **Node 22** in `Dockerfile.frontend` and the CI frontend job (clears the `@axe-core/playwright` EBADENGINE warning from E). Check it with one `docker build` of the web image, under the lock.
* **A3 weights hosting:** ask the human to choose a GitHub release or Hugging Face for `yolov8s_phone_*` (AGPL-3.0 derivative). Then teach `download_models.py` to fetch it, and only switch `Settings.object_model` after A3's acceptance passes.

## Part 6: merges and integration
Order: **A3** (after the Kaggle run) → **B3** → **C3**. Use the CLAUDE.md checklist and run each stream's acceptance commands myself. After all three:
* `evaluate_pipeline.py --profile exam_strict`, `evaluate_tracking.py` and `benchmark_pipeline.py` on `main`;
* publish `docs/plan/reports/eval-baseline-W3.md`;
* manually check two sessions in proctor view plus the People section;
* update `01-PLAN.md` (W3 done, W4 briefs next).

## Things only the human can do
1. Run A3's Kaggle notebook and drop the zip into `models/finetunes/`.
2. Record `two_seats.mp4` and `swap_subject.mp4` (shot list in `03-DATA.md`; needs one consenting volunteer).
3. Choose where the fine-tuned weights are hosted.

## Acceptance
`uv run ruff check . ; uv run ruff format --check . ; uv run mypy backend scripts ; uv run pytest` (with the integration marker against the dev DB) green, `backend/` coverage ≥ 95% (it is 97% now), and `uv run mkdocs build --strict` clean. The dev API purges on its own schedule (verify by setting the hour to now in a test), and the dry-run matches the real run on seeded data.
