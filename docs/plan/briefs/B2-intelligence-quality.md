# Brief B2: Activity + anomaly quality on real clips, new profiles (Codex, wave 2)

**Worktree / branch:** `..\yCiC-wt\intelligence` on `feat/intelligence` (already fast-forwarded to `main`; all W1 work is merged).
**Read first:** `AGENTS.md`, your W1 report, `docs/plan/03-DATA.md` (labeling rules: gaps unscored, overlapping rows allowed), `docs/plan/reports/eval-baseline-W1.md`, `scripts/evaluate_pipeline.py`.
**Goal:** correct activity labels and trustworthy alerts on the 8 labeled clips (`absent.mp4` added 2026-12-03; run `git merge --ff-only main` to get its labels) in `data/sample_videos/` (present in your worktree).

## Owned paths
Same as W1 (`backend/activity/ anomaly/ pipeline/`, `data/rules/`, `scripts/train_activity_model.py`, `collect_training_data.py`, `evaluate_activity_model.py`, your test dirs). `scripts/evaluate_pipeline.py` is lead-owned: run it, don't edit it. Stream A (in parallel) is fixing perception signals: phone at chest height, a book counted as a second person, gaze calibration, pose lost while turning. **Don't work around perception bugs in your code.** Design against correct signals, and measure with the current ones.

## Baseline problems (lead's end-to-end run, exam_strict, 2026-12-03)
Overall activity accuracy was 62.9% (focused 96%, second_person 93%, talking 74%, phone 66%, book 37%, look_away 29%, idle 23%). The causes on your side:

1. **Alerts with no rule.** `focused.mp4` 84–94 s: a hand on the chin drove the Ledoit-Wolf deviation to HIGH with `flags: []`. A deviation-only score must not reach HIGH by itself. Cap it (e.g. deviation alone ≤ medium, configurable on `RuleProfile` via a contract request if a new field is needed; meanwhile use a frozen-dataclass constant), and/or require persistence. Target: **no medium/high event during focused_work on any clip**.
2. **reading/writing → focused_work.** `book.mp4`: reading 16–38 s and writing 43–53 s are classified focused_work. Use `book_visible`, head pitch and hand positions. Writing = head down, hands low at the desk, no phone.
3. **looking_away → focused_work / idle.** Partly gaze (A is fixing it), but the heuristic also needs head yaw/pitch magnitudes, not only `gaze_off_screen`.
4. **Label lag ≈ 3–4 s.** The 30-frame window at stride 5 delays every change. Get change latency to ≤ 2 s without flicker: shorter effective window for the heuristic, causal majority smoothing, hysteresis.
5. **phone_use → focused_work / idle** at the start of phone segments. Some of this is A's detection miss, but `hand_near_face`/`hand_near_ear` + `phone_near_hand` combinations must map to phone_use.

## Deliverables
1. **Fast iteration loop.** Use `scripts/collect_training_data.py --from-video ... --labels data/sample_videos/labels.csv` (extend it if needed) to cache per-clip recordings under `data/training/clips/`. Stream A is adding the same cache via `scripts/evaluate_perception.py`, so reuse its files if present. Add `scripts/evaluate_activity_model.py --clips` mode that scores the heuristic, GRU and hybrid **from the cache** against labels.csv in seconds. Re-run it whenever A's fixes land on `main`.
2. Fixes for problems 1–5, each with a unit test (synthetic `make_fused` streams) and a regression test on the cached clip features. The cache is git-ignored, so mark those tests `models` and generate the cache in the test setup if missing.
3. **GRU on real data.** Train the GRU on the clip cache plus synthetic data. Evaluate with **leave-one-clip-out** cross-validation and report per-clip accuracy vs the heuristic. `build_classifier` must pick the hybrid only when its LOCO accuracy beats the heuristic. Record the decision and numbers in the report. (≥ 2 h of human recordings come later via the collector; keep that path working.)
4. **Two new built-in profiles** in `data/rules/` (M2 scope): `security_strict` (any second person or unauthorized device → high fast; absence alerts; no gaze rules) and `call_center` (talking is normal; phone_near_face is normal during calls, but long absence, multiple people, idle > 2 min and eyes closed are flagged). Profile tests must load all five and run a synthetic stream through each.
5. Re-check `exam_strict`, `workspace_balanced` and `self_track` against the clips: min durations, cooldowns, thresholds, EMA alpha. Document each changed value and why in the report.

## Acceptance (the lead runs these on your branch, after merging A2 if it has landed)
* `uv run python scripts/evaluate_pipeline.py --profile exam_strict`:
  * overall activity accuracy ≥ **85%**; every clip ≥ **70%** except `idle.mp4` (improvised, ≥ 55%)
  * "Max level during focused_work" = none or low on **every** clip
  * phone.mp4: high within 3 s of the phone appearing (27 s, assuming A2's detection fix; otherwise report the delay against the first `phone_visible` frame)
  * second_person.mp4: ≥ medium within 2 s of 24 s; look_away.mp4: an event during the sustained looking-away span
  * absent.mp4: an `absent` event within the profile's absence duration (+2 s) of 16 s, and the label returns to focused_work within 2 s of 37 s. Baseline: medium at 19.9 s, 64% clip accuracy, limited by A's phantom-pose bug (A2 problem 6)
* Your `--clips` evaluation shows the same numbers from the cache (± 2 points).
* `uv run pytest` and `uv run pytest -m models` green; ruff, format and `mypy backend scripts` clean; coverage ≥ 90% (activity, anomaly), ≥ 85% (pipeline).
* Report `docs/plan/reports/B2-intelligence-quality.md` with before/after tables.
