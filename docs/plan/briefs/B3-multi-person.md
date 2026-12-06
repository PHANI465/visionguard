# Brief B3: Multi-person tracking, re-ID, seats and phone episodes (Codex, wave 3)

**Worktree / branch:** `..\yCiC-wt\intelligence` on `feat/intelligence`. **Start only after the lead's contract commit `feat(core): W3 people and phone-episode contracts` is on `main`**, then run `git merge --ff-only main`.
**Read first:** `AGENTS.md`, `docs/plan/00-ANALYSIS.md` §5 (licensing, privacy), `docs/plan/02-CONTRACTS.md` (new "People" and WS sections), `backend/core/types.py` (`TrackedPerson`, `PresenceState`, `PhoneInteraction`, new `Signals` fields), `backend/core/events.py` (`PersonEvent`, `PhoneEpisodeEvent`), your B2 report, `A2-perception-quality.md` (CLIP region stage, evidence hold), `docs/plan/03-DATA.md` (ground truth files).
**Goal:** every person in view gets a session-scoped identity that survives occlusion and leaving/re-entering the frame. Each person has a seat and a presence timeline, and phone use becomes per-person episodes with an interaction type. The activity and anomaly pipeline keeps describing one primary subject, chosen by identity instead of "largest box this frame", and flags a different person taking the subject's seat. Single camera only: cross-camera handoff is out of scope.

## You own
* Your B paths: `backend/activity/ anomaly/ pipeline/`, `data/rules/`, your scripts and test dirs.
* New: **`backend/tracking/**`**, **`tests/test_tracking/**`**, **`scripts/evaluate_tracking.py`**, `tests/test_scripts/test_evaluate_tracking.py`.
* Transferred from stream A for this wave (A3 works only in `scripts/` and does not touch them): `backend/perception/{fusion.py, perceptor.py, overlay.py}`, `tests/test_perception/`.
* `backend/objects/detector.py`: **only** to pass a tracker config (the ByteTrack yaml lives in `backend/tracking/`). Nothing else in `backend/objects/`.
* `scripts/download_models.py`: only if your chosen embedder needs a download. Add one self-contained function. A3 merges first and the lead resolves any conflict.
* Lead-owned, so don't edit: `backend/core/**`, `backend/config.py`, `backend/db/**`, `backend/api/**`, `backend/events/**`, `scripts/evaluate_pipeline.py`, `data/sample_videos/*.csv`. The lead's contract commit adds the Settings fields `people_tracking_enabled` and `max_tracked_people`. Request anything else in `CONTRACT_REQUESTS.md`.

## Hard rules for this brief
1. **No biometric storage.** Appearance embeddings live in memory for the session only. Never persist, log, or send them over WS or webhooks, and drop them when the runner closes (test this). No face recognition: identity comes from body appearance plus position.
2. **License first (00-ANALYSIS §5).** The shipped default embedder must have code and weights you may redistribute and use commercially. OSNet/ResNet weights trained on Market-1501, DukeMTMC-reID (withdrawn) or MSMT17 (withdrawn) **cannot be the default and cannot be downloaded by `download_models.py`**. You may benchmark them locally for reference, labelled as such. The report needs a license table (model, code license, weights license, training data).
3. **Test data stays test data.** Tune thresholds (re-ID similarity, seat radius, confirm times) on the OEP **tune split** only (below). The 8 clips and the new clips are acceptance data: score each finished candidate on them once, and report every candidate you scored.
4. **Frame timestamps for every duration** (seat settle, left/returned, episode start/end, confirm times). Thresholds go in frozen dataclasses in `backend/tracking/`.
5. **Heavy-job lock (lead amendment, all W3 streams).** Heavy means `pytest -m models`, any `scripts/evaluate_*.py`, `benchmark_pipeline.py`, OEP runs, or anything that loads all perception models for more than a minute. Before one, create the lock atomically: `New-Item ..\yCiC-wt\HEAVY.lock -ItemType File -Value "B3 <command> <ISO time>" -ErrorAction Stop`. If that fails because the lock exists and is under 3 h old, do non-heavy work and try later. Delete the lock when done, also on failure. Also require ≥ 5 GB free RAM (`(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB`) and no `docker build` or prod stack in `docker ps`. Use `workers=0`; anything stored goes on E:.

## Data
* **Clips with ground truth** (the lead commits `data/sample_videos/people.csv` and `phone_episodes.csv` with the contract commit; format in `03-DATA.md`):
  * `absent.mp4`: the subject leaves and returns, so it must be relinked.
  * `second_person.mp4` and `talking.mp4`: a distinct second person appears.
  * `phone.mp4` and `idle.mp4`: phone episodes with calling and texting.
  * Every other clip: one person, who must never switch identity.
* **New clips (the human records them, the lead labels them; shot list in `03-DATA.md`):**
  * `two_seats.mp4`: two people; one leaves and returns, one has phone episodes, then they swap seats.
  * `swap_subject.mp4`: the subject leaves and a different person sits down.

  Build and test without them, and finish their acceptance items when they land.
* **OEP** (`data/external/oep/`, local only, never committed): sort subject IDs and use the **first half as the tune split** and the second half as the test split. Positive pairs: the same subject, crops ≥ 60 s apart. Negative pairs: different subjects. Note in the report that different rooms make negatives easier than in a real shared room.

## Deliverables
1. **Tracking** (`backend/tracking/`): persistent `person_id` (1-based, session-scoped) from the YOLO person tracks that `detector.py` already produces with ByteTrack. Tune the tracker config for 5 FPS. Associate each pose and face with a track. Track at most `max_tracked_people`. People beyond the pose and face limits (`pose_max_persons`, `face_max_faces`) are box-only tracks (`pose_index=None`).
2. **Re-ID.** An `AppearanceEmbedder` interface and a per-person gallery. A new track is relinked to a person who left only on cosine similarity plus a position prior. Two tracks visible at the same time are never merged. Evaluate at least:
   * (a) an HSV/colour-histogram baseline (no model);
   * (b) the CLIP ViT-B/32 image encoder already shipped (MIT);
   * (c) OSNet with ImageNet-only weights (torchreid, MIT).

   Pick the default on the tune split. Compute embeddings off the hot path: at track birth, on re-entry and every few seconds, in their own thread like the CLIP region stage. Total added p95 must be ≤ 10 ms.
3. **Seats and presence.** A person who stays seated for `seat_settle_s` gets a seat: a zone around their median box. Presence is `present` (in own seat), `away` (visible, outside it) or `absent` (not visible), with hysteresis. Emit `PersonEvent`s for `appeared`, `state_changed` (present ↔ away while visible), `left`, `returned` (with `absent_s`, the time gone) and `seat_changed`. Every event carries `state`, the person's presence *after* it; the API derives presence intervals from that field alone, so every presence change must produce an event.
4. **Primary subject by identity.** The primary is the first person who settles into a seat (the enrolled subject). Activity, gaze, `Signals` and the face association all describe the same primary person. Today face association uses pose `persons[0]` in parallel with objects; keep the branches parallel, using the previous frame's identity the way the CLIP region stage uses the previous person box. If someone else holds the primary seat for `subject_confirm_s` while the subject is absent, that occupant becomes the primary and `Signals.subject_mismatch` is true; emit `PersonEvent(event="subject_mismatch")`. Define what happens when the subject is absent and only a passer-by is visible, and document it. It must not regress any B2 alert check.
5. **Phone episodes and interaction type (FPI).**
   * Evidence per person:
     * The primary uses the fused phone evidence (YOLO box, CLIP region and evidence hold), not YOLO boxes alone. Otherwise A2's recall work is lost.
     * Other people use YOLO phone boxes that overlap their box, plus hand keypoints when they have a pose.
   * An episode opens after `min_start_s` of evidence and closes after `max_gap_s` without it, measured on frame timestamps.
   * `PhoneInteraction`:
     * `calling`: phone near the ear or face side;
     * `texting`: phone in hand below the chin with the head pitched down;
     * `browsing`: phone raised toward the face, face turned to it;
     * `holding`: anything else.

     Box-only people can only reach `calling` (phone box in the top of the person box) or `holding`.
   * Emit `PhoneEpisodeEvent` `started` and `ended`, with the dominant interaction and per-type seconds. `Signals.phone_interaction` carries the primary's current type (`"none"` otherwise).
6. **Runner and overlay.**
   * The runner emits the new events with frame timestamps.
   * At session end it emits `ended` for open phone episodes **before** the `session ended` lifecycle event, so the summary includes them. It does **not** emit `left` for people still visible: the API closes their open intervals at the session end (contract 2026-12-04).
   * `OverlayPerson` carries `person_id`, `seat`, `state` and `phone`. Box-only tracks send `keypoints: []`.
   * With `people_tracking_enabled=false` the pipeline behaves exactly as in B2.
7. **Rules.** Add a `subject_changed` rule (`subject_mismatch == true`) to `exam_strict` and `security_strict`. Choose its duration and severity from the tune split and justify them. Propose `phone_interaction` rules for `workspace_balanced` and `self_track` (for example, long texting). The lead decides at merge. Profile tests cover every changed profile.
8. **Stale clip caches must fail loudly** (lead finding at the A3 review, 2026-12-04). `tests/test_activity/test_clip_quality.py` silently reused a perception worktree's cache from before B2, and three tests failed for reasons unrelated to the code under test. Stamp each cache with a perception fingerprint (for example a hash of `Settings` perception fields, the model file names and the perception package version). Rebuild or refuse a cache whose fingerprint differs, in both the tests and `evaluate_activity_model.py --clips`. Your tracking replay cache needs the same fingerprint.
9. **Evaluator** `scripts/evaluate_tracking.py`. It scores identity, presence and episodes against the CSVs. Replay the cached perception where possible so it runs in seconds. Flags: `--oep --split tune|test`, `--embedder <name>`, `--out <md>`.

## Acceptance (the lead runs these on your branch)
1. **Re-ID on the OEP test split** (never tuned on): at the shipped threshold, the false-match rate is **≤ 1%**. Report the true-match rate (aim for ≥ 80%) for every embedder, including any research-weights reference.
2. **Identity on the clips:**
   * 0 primary ID switches on focused, phone, book, look_away and idle.
   * absent.mp4 has **one** person ID: `left` within 2 s of 16 s (the frame is empty from 16 s) and `returned` between 33.5 s and 39 s (re-entry settles from 33.5 to 37 s).
   * second_person and talking: the second person gets a distinct ID, and the primary never moves to them.
   * New clips, when recorded:
     * re-entries are relinked;
     * a swap emits `seat_changed` for both people within 3 s;
     * `swap_subject.mp4` raises `subject_mismatch` within `subject_confirm_s` + 2 s;
     * `subject_mismatch` never fires on any other clip.
3. **Presence:** per person, ≥ 95% of scored seconds have the correct state (gaps are unscored).
4. **Phone episodes:** every true episode in phone.mp4 and idle.mp4 is matched by exactly one predicted episode (temporal IoU ≥ 0.5). No episode opens during labelled focused_work on any clip. In phone.mp4, ≥ 70% of the seconds in the calling segment and in the texting segment get the right interaction.
5. **No regression** (`uv run python scripts/evaluate_pipeline.py --profile exam_strict`): overall activity ≥ 90.6% (or the post-A3 number if A3 merged first), every B2 alert check passes, and the A2 signal targets hold.
6. **Latency** (`scripts/benchmark_pipeline.py`): on focused.mp4, p95 ≤ 150 ms and ≥ 4.8 FPS. Also report second_person.mp4 and the per-stage added cost.
7. **OEP generalization:** subject ID switches per minute on the test split, with proctor walk-ins excluded. Reported, with no target.
8. **Gates:** `uv run ruff check . ; uv run ruff format --check . ; uv run mypy backend scripts ; uv run pytest` and `uv run pytest -m models` green.
   * Coverage ≥ 90% on `tracking`, activity and anomaly; ≥ 85% on pipeline; perception stays where A2 left it.
   * Unit tests (synthetic): relink after a gap, no merge of co-visible tracks, seat swap, presence hysteresis, episode open/close/merge on timestamps, FPI types from synthetic keypoints and boxes, the primary-by-identity rule, the gallery cleared on close, and the tracking-disabled path identical to B2.

If item 1, 2 or 4 misses after an honest run, don't fit to the clips. Report the numbers, the failure cases and what you'd try next.

## Report
`docs/plan/reports/B3-multi-person.md`:
* the embedder license table and comparison;
* the chosen thresholds and how the tune split picked them;
* every acceptance item with numbers;
* latency by stage;
* the primary-subject rule as implemented;
* rule proposals;
* deps added, deviations, contract requests and known limits (clothing changes, crowded rooms, people beyond the pose limit);
* exact commands.

## Amendment 2026-12-04 (lead, after the first acceptance run at 80f7489)
* **Ownership widened:** B3 now also owns `backend/objects/{region.py, detector.py}` and `tests/test_objects/`. This grants the B3 contract request (primary ROI and handheld evidence ownership). A3 is closed and doesn't touch these files. The A2 signal targets in item 5 still apply.
* **RAM floor for heavy commands:** 3.5 GiB available (the measured peak was 2.8 GiB in `pytest -m models`). The rest of rule 5 is unchanged.
* **Iterate offline:** cache the per-frame perception inputs to the tracker once, under the lock and fingerprinted, then tune tracking against the cache without the lock. Only the final acceptance run re-runs the models.
