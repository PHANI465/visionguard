# Brief B: Intelligence (Codex chat #2)

**Branch / worktree:** `feat/intelligence` at `..\yCiC-wt\intelligence`
**Goal:** turn a stream of `FusedFeatures` into activity labels, anomaly scores and events, run whole sessions (`SessionRunner`/`PipelineManager`), and provide the tools to record labeled data and train the activity model.
**Read first:** `AGENTS.md`, `docs/plan/00-ANALYSIS.md` (C1, C5–C9), `backend/core/*.py` (especially `protocols.py`, `rules.py`, `events.py`, `testing.py`), `docs/plan/02-CONTRACTS.md` (WS messages).
**Independence:** stream A (perception) is built in parallel. Code against `backend.core.protocols.Perceptor/FrameSource` and test with `backend.core.testing.make_fused` plus your own fakes. Import A's concrete modules **only** inside `build_*` factory functions and scripts, never at module import time in tested code.

## You own

`backend/activity/ backend/anomaly/ backend/pipeline/ data/rules/ scripts/collect_training_data.py scripts/train_activity_model.py scripts/evaluate_activity_model.py tests/test_activity/ tests/test_anomaly/ tests/test_pipeline/`

## Golden rule: time comes from frames

Every duration (rule `min_duration_s`, cooldowns, baseline window, EMA, status cadence) uses **`FusedFeatures.timestamp`, never the wall clock**. File sessions are processed faster than real time and must produce the same events as live ones.

## 1. `backend/activity/`

* `heuristic.py`: `HeuristicActivityClassifier` (name `heuristic-v1`) implementing `ActivityClassifier`. It computes per-window fractions of signals, then applies a **priority-ordered** decision list. All thresholds live in a frozen `HeuristicThresholds` dataclass:
  1. `absent`: no pose and no face in ≥ 60% of frames.
  2. `multiple_people`: person_count ≥ 2 or face_count ≥ 2 in ≥ 40%.
  3. `phone_use`: (phone_visible ∧ (phone_near_hand ∨ phone_near_face)) ≥ 30%, or hand_near_ear ≥ 50%.
  4. `looking_away`: gaze_off_screen ≥ 50%.
  5. `talking`: std(MAR) over the window > 0.08 and mean MAR > 0.15.
  6. `reaching`: reaching ≥ 30%.
  7. `reading`: book_visible ≥ 40%, or head pitch < −15° in ≥ 60% with low head motion and no writing evidence.
  8. `writing`: head pitch < −20° ≥ 50%, and a wrist below the shoulders with small, continuous motion. Compute wrist speed from vector slots `pose_15/16_x/y`, normalized coords, with a band between still and gesturing.
  9. `idle`: eyes_closed ≥ 40%, or (very low total keypoint motion ∧ gaze_stability < 0.4 ∧ slouching ≥ 50%).
  10. else `focused_work`.

  Confidence = the winning rule's support fraction, scaled into 0.5–1.0. `probabilities` is a normalized score per label (all 10 keys present).
* `model.py`: PyTorch `ActivityGRU` (input = FEATURE_DIM + first-difference features, 2-layer GRU, hidden 64, dropout 0.2, linear head → 10). `TemporalModelClassifier(path)` (name `gru-v1`) loads a checkpoint `{state_dict, schema_version, labels, window, stride, mean, std, metrics, created_at}`. It **refuses** a schema_version ≠ `FEATURE_SCHEMA_VERSION` with a clear error. Import torch lazily.
* `hybrid.py`: `HybridActivityClassifier(heuristic, model | None, threshold)`:
  * Deterministic overrides first: absent and multiple_people from the heuristic's counts always win (C9).
  * Otherwise use the model if it is loaded and its confidence ≥ `settings.activity_confidence_threshold`, else the heuristic.
  * **Hysteresis:** switch label only if the new label's confidence ≥ threshold, else keep the previous one. Set `changed` correctly.
  * `build_classifier(settings) -> ActivityClassifier`.

## 2. `backend/anomaly/`

* `rules.py`: `RuleEngine(profile: RuleProfile)` with `update(signals, activity_label, ts) -> RuleEvaluation(score, active: list[str], newly_active: list[str])`.
  * Per-rule state: `condition_since_ts`, `active`, `last_fired_ts`. A rule becomes active when the condition has held ≥ `min_duration_s`, and stays active while the condition holds.
  * `newly_active` respects `cooldown_s`: a rule that re-activates within its cooldown is active but not "new".
  * A `None` signal value makes the condition False. Numeric ops use floats; bool ops compare bools; the `activity` pseudo-signal compares the label value.
  * Score = **max** severity of active rules (0 if none).
  * Disabled rules are ignored.
* `baseline.py`: `GaussianBaseline(window_s, min_samples=150, max_extend_factor=3)` over `backend.core.features.BASELINE_INDICES`:
  * Collect only frames with pose ∧ face present ∧ no active rule.
  * Ready when elapsed ≥ window_s ∧ samples ≥ min_samples. If samples are still short at 3 × window_s, mark it `failed` (deviation = 0; expose the reason).
  * Fit with **Ledoit-Wolf shrinkage** (sklearn). d² = Mahalanobis. p = chi2.cdf(d², k). `deviation = clip((p − 0.99) / 0.01, 0, 1)`, so ≈1% of normal frames are non-zero.
  * Frames without pose/face get deviation 0 (absence is the rules' job). Expose `progress` 0..1.
  * **Acceptance tests:** synthetic Gaussian data → ≥ 97% of held-out frames have deviation < 0.3. A 5σ shift on 3 dims → deviation > 0.8. Covariance stays well-conditioned with 150 samples × 27 dims.
* `scorer.py`: `HybridAnomalyScorer(profile)` implementing `AnomalyScorer`:
  * raw = max(rule_score, deviation) (0 if `severity_enabled` is False). Then EMA with `ema_alpha`.
  * Level from `profile.thresholds`, with hysteresis: leaving a level requires dropping 0.05 below its threshold.
  * `is_event` when (a) the level rises above `none`, or (b) `new_flags` is non-empty and level ≥ low. Respect `event_cooldown_s` per level. A rise to a *higher* level always fires.
  * Never fire when `alerts_enabled` is False (flags still reported).
  * `build_scorer(profile, settings) -> AnomalyScorer`.

## 3. `data/rules/*.json` (validate against `backend.core.rules.RuleProfile`)

* `exam_strict.json`:
  * phone_detected (phone_visible, 0.5 s, 0.8)
  * phone_in_hand (phone_near_hand, 0 s, 0.85)
  * second_person (person_count ≥ 2, 1 s, 0.9)
  * multiple_faces (face_count ≥ 2, 1 s, 0.9)
  * looking_away (gaze_off_screen, 5 s, 0.5)
  * looking_away_long (gaze_off_screen, 15 s, 0.75)
  * absent (face_present == false, 5 s, 0.7)
  * hand_near_face (10 s, 0.3)
  * hand_near_ear (3 s, 0.6)
  * book_visible (2 s, 0.6)
  * cheat_sheet_visible (1 s, 0.8)
  * earbuds_visible (1 s, 0.8)
  * second_screen_visible (3 s, 0.7)
  * talking (activity == talking, 5 s, 0.5)
  * Thresholds 0.3/0.6/0.8, cooldown 10 s.
* `workspace_balanced.json`: phone_use (activity, 60 s, 0.4), absent (face_present false, 300 s, 0.3), slouching (posture == slouching, 600 s, 0.3), eyes_closed (20 s, 0.5). Thresholds 0.35/0.65/0.85. Baseline on, `event_cooldown_s` 120.
* `self_track.json`: same detections as workspace, but `alerts_enabled=false`, `severity_enabled=false`, baseline off.
* Add a loader `backend/anomaly/profiles.py`: `load_builtin_profiles(rules_dir) -> dict[str, RuleProfile]`.

## 4. `backend/pipeline/`

* `runner.py`: `SessionRunner(session_id, source, perceptor, classifier, scorer, sink: EventSink, snapshots: SnapshotStore | None, settings, save_flagged_frames: bool)`. It runs in its **own thread**:
  1. Open the source; emit `StatusEvent(starting)` and `SessionLifecycleEvent(started)`.
  2. Per frame: perceptor → window buffer (`collections.deque(maxlen=window_size)`; don't import stream A's buffer) → `OverlayEvent` (use stream A's `to_overlay_event` via an injectable callable, so tests can stub it) → every `stride` frames classify → `ActivityEvent` (with `feature_vector` = window mean rounded to 4 dp) → scorer → on `is_event`, an `AnomalyEvent` (snapshot via `SnapshotStore` when enabled, passing face boxes for blurring).
  3. `StatusEvent` every 2 s of frame time and on every state change (`calibrating` until the baseline is ready, then `running`, plus `reconnecting`). It includes fps, p50/p95 latency over the last 50 frames, frames processed/dropped, and baseline_progress.
  4. End conditions:
     * File exhausted → `completed`.
     * `SourceError` → `error` with a message.
     * `stop()` → `completed`.
     * Browser source idle > 60 s → `completed` with a message.
     * Unhandled exception → `error`. Log it and never crash the process.
     * Always emit `SessionLifecycleEvent(ended)` and close everything in `finally`.
  5. `stats` property (frames, fps, last activity, last anomaly result) and `latest_frame()` (the last RGB frame + fused, for the MJPEG preview).
* `manager.py`: `PipelineManager(settings, sink, snapshots, perceptor_factory, source_factory)`:
  * `start(session_id, source_type, source_id, target_fps, profile: RuleProfile) -> SessionRunner`. Raises `CapacityError` above `max_concurrent_sessions` and `SourceError` if the source can't open (open synchronously before returning).
  * `stop(session_id)`, `get(session_id)`, `browser_source(session_id)` (for the ingest WS), `active_ids()`, `shutdown()` (stops all, joins with timeout).
  * Factories default to stream A's `open_source`/`build_perceptor`, imported lazily.
* `worker.py`: Celery app (`backend.pipeline.worker`, Redis broker from settings). Task `reprocess_file(session_id)` runs a file session headless through the same runner with a sink that writes directly to the DB via a callback injected by stream D. Note in the docstring: on Windows run `celery -A backend.pipeline.worker worker --pool=solo`.

## 5. Training tooling (CPU-friendly)

* `scripts/collect_training_data.py --source 0 --out data/training/activities --subject <id>`:
  * Live window via `draw_overlay` (stream A). Keys `1..0` set the current ground-truth label (show it on screen), `space` pauses, `q` quits.
  * Saves `<subject>_<timestamp>.npz` (vectors, labels, timestamps, schema_version) and a JSONL of signals.
  * `--from-video path --labels labels.csv` (`start_s,end_s,label`) labels recorded videos offline.
* `scripts/train_activity_model.py --data ... --epochs 50 --out models/activity_gru.pt`:
  * Windows of 30 with stride 1 for training. Label = majority of the window's last 10 frames.
  * **Split by recording file (no leakage)** 80/10/10, stratified as far as possible.
  * Augmentations: time-warp, feature dropout, Gaussian noise, left/right mirror (swap landmark pairs, negate x and yaw).
  * Class-weighted CE, AdamW, early stopping on val macro-F1. Save the checkpoint per `model.py`.
* `scripts/evaluate_activity_model.py`: per-class P/R/F1, macro-F1 and confusion matrix for **heuristic vs GRU vs hybrid** on the test split (the spec's "rule-only vs hybrid" comparison). Also anomaly AUC-ROC when event labels exist. Writes `docs/plan/reports/activity-eval-<date>.md`.
* Synthetic smoke data: `--synthetic` generates a small labeled dataset from `backend.core.testing` patterns, so training and eval run end-to-end in CI in < 60 s.

## 6. Tests (≥ 90% coverage on activity/anomaly, ≥ 85% on pipeline)

* Heuristic: one test per label with crafted windows, priority conflicts (phone + looking away → phone_use), hysteresis, short windows (len 1).
* RuleEngine: duration thresholds, cooldown, None signals, activity rules, disabled rules, max scoring.
* Baseline: the acceptance tests above, poisoned-start exclusion, failed state.
* Scorer: EMA, level hysteresis, event firing/cooldown, alerts/severity disabled.
* Runner/manager: fake source (scripted frames, exhaustion, errors, reconnect states) + fake perceptor + recording sink. Assert exact event sequences for a scripted 3-minute file session (golden test): started → status(calibrating…) → activity… → anomaly(phone) → … → ended. Also stop(), capacity limit and the exception path.
* GRU: forward shapes, checkpoint round-trip, schema-version refusal, a 2-epoch synthetic training run.

## Acceptance

All tests green, ruff + mypy strict clean on owned paths, `uv run python scripts/train_activity_model.py --synthetic --epochs 2` works. Commit on `feat/intelligence`. Write `docs/plan/reports/B-intelligence.md`.
