# Shadow replay, release health and the incident drill (VG-04)

Two releases, one input stream. The **active** release drives the session as usual; a **shadow** release sees the same hands and only feeds an aggregate health report. The report says whether the release under watch is healthy, and an alarm becomes an **operator signal**. The operator records a decision and, if it is a rollback, performs it explicitly with the VG-03 `rollback` command, which cites the signal. A scripted drill does all of this against an injected fault.

Opt-in and offline or staging only. The API never attaches a shadow release, no server code path changed, and with `RELEASE_STAGING_DIR` unset nothing here is imported. Monitoring and privacy defaults are unchanged: no recording, no new persisted data, no new alerts.

## What runs where

```
offline   shadow-replay --source fixture|heldout
            frozen landmark cohort -> active.predict, shadow.predict (back to back, same case)
            -> ShadowAggregator (labeled: quality reported)

staging   shadow-replay --source video --state-dir S   (and the drill)
            PipelineManager.start (in-memory event sink) -> build_staged_perceptor(shadow=tap)
              hands branch -> ObservedGestures.predict
                active release .predict  -> returned to the session, unchanged  -> product
                ShadowTap.observe(same landmarks, active outcome, its duration)
                  shadow release .predict -> ShadowAggregator only              -> report
```

* **The shadow cannot reach the product.** `ShadowTap` holds the aggregator and the shadow model, nothing else: no event sink, repository, recorder, webhook dispatcher or alert path. It returns nothing and swallows its own failures (`tap_failures`). `backend/model_release/shadow.py` and `replay.py` import no database, API, event-bus or HTTP module (tested: `test_monitoring_code_holds_no_product_service`).
* **Checked at the boundary the product uses.** A session's event sink is the only route to the database, the WebSocket, webhooks and alerts. `--compare-disabled` reruns the same video with the shadow off and compares everything the session emitted. `--control` adds a second shadow-off run to show what differs between two identical runs anyway.
* **The shadow is never bound or loaded as a session's release:** `loads` records only the active release.
* **Shadow cost.** The shadow predict runs inline on the hands branch thread, right after the active one, so it adds its own duration to each hand (here a median of about 0.5 ms, p95 1.2 to 1.6 ms). The report measures it, and outputs are unchanged.

## Clocks

| Clock | Used for |
|---|---|
| Replay frame time (a video frame's timestamp; for a cohort, case index / `--replay-hz`) | Windows and the alarm. Pipeline semantics never use the wall clock |
| Monotonic `perf_counter_ns` | Per-call latency, profiling only |
| UTC | `created_utc` on reports and operator records, and the drill timeline |

## Report (`vg-shadow-report/1`)

Saved under `<state-dir>/monitoring/reports/<name>.json` (or `--out`). It never contains a landmark, image, case id or subject: only counts, rates, digests and release identities (tested).

| Field | Content |
|---|---|
| `mode`, `evidence_label`, `replay` | offline or staging; fixture / heldout / staging drill; cohort id + digest + cases, or video SHA-256 + frames + rule profile; `labeled` |
| `active`, `shadow`, `subject` | release refs, manifest and artifact digests (staging: generation and load id). `subject` is the release under watch: `shadow` (a candidate before activation) or `active` (after activation, against the previous release, or alone) |
| `injected` | a drill's injected fault (`ref`, `latency_ms`, `error_every`, `expected_error_rate`) or null |
| `policy` | monitor policy id, revision, digest, thresholds |
| `totals` | `attempted` predictions, `samples` (valid pairs with a shadow, attempted predictions without), replay span. Per side: errors and error kinds, `predictions`, abstained and abstention rate (top class maps to a gesture but is below its threshold, as the evaluation counts it), `fallback` (always 0: staging never falls back), per-class `output_mix`, latency p50/p95 with sample count. Pairs: `valid_pairs`, `missing_pairs` by cause (`active_failed`, `shadow_failed`, `both_failed`), `disagreement` with denominator, paired latency delta (shadow minus active) and p95 ratio |
| `quality` | only when every replayed hand has a label: per side accuracy, macro F1, critical (middle finger) precision and recall with denominators, per label. Otherwise `reported: false` with the reason (unlabeled, or partially labeled) |
| `slices` | named slices the replay really has: the label for cohorts, plus side, rotation and aspect for the authored fixture. Each slice has samples, disagreement and per-side accuracy, with `too_small` below 20. HaGRID has no condition metadata and videos have none (`reported: false`) |
| `windows` | consecutive windows of replay time: attempted, valid pairs, disagreement, error rates, p95 per side, `status` (`ok`, `breach`, `insufficient_support`), breached checks. A window with no hand at all appears empty |
| `checks` | the same checks over the whole replay |
| `health` | `status`, `reasons`, the `alarm` (first and last window, replay second it was raised), support counts |
| `session` (staging) | frames, hands-branch failures, product summary (event counts, overlay gestures, alerts, product-stream digest, detector-geometry digest); `side_effect_check` with `--compare-disabled` |

## Monitor policy and how to read it

Pinned in `backend/model_release/policies/monitor_v1.json` (`vg-gesture-shadow-monitor` r1) before any replay was scored.

| Setting | Value | Meaning |
|---|---|---|
| `window_s` | 5 | window length in replay seconds (25 frames at 5 fps) |
| `min_window_samples` | 20 | a check counts in a window only with at least 20 samples in its denominator; otherwise `insufficient_support`, which neither breaches nor alarms |
| `min_total_samples` | 60 | fewer samples overall: `insufficient_evidence` |
| `alarm_after_windows` | 2 | **alarm** = 2 consecutive supported windows that each breach a check. An empty or thin window breaks the run |
| `max_error_rate` | 0.02 | failed predict calls / attempted, for the active release (always: it is the product path) and the subject |
| `max_disagreement` | 0.10 | pairs with different gestures / valid pairs. A drift sentinel between two releases, not quality |
| `max_abstention_increase` | 0.05 | subject abstention rate minus the reference's |
| `latency_p95_ratio_max` + `latency_p95_delta_min_ms` | 1.5 and 5 ms | the subject's p95 must be both 1.5x the reference's **and** 5 ms above it. Per-call timings are tens of microseconds to about a millisecond, while a scheduler preemption is milliseconds, so a ratio alone would alarm on noise. The gate's 1.10 p95 ratio (held-out, interleaved timing) stays the promotion rule |
| `min_support` (slices) | 20 | slices below it are labeled thin; the eval spec's minimum |

| Health | Meaning | Exit |
|---|---|---|
| `healthy` | enough support, nothing breached | 0 |
| `watch` | a supported window or the totals breached, but not in 2 consecutive windows | 8 |
| `alarm` | 2 consecutive supported windows breached; writes an operator signal when the replay has `--state-dir` | 6 |
| `insufficient_evidence` | fewer than 60 samples or fewer than 2 supported windows | 7 |

Other exits: 4 refused (bad arguments, no previous release), 5 not ready (the active release cannot bind), 9 the product differed with the shadow on.

Quality never decides the alarm: the gate decides quality before activation. Monitoring watches errors, drift, abstention and latency.

## Operator runbook

**Triage an alarm.**
1. `status --state-dir S`. The `monitoring` lines show the signal: reasons, active release and generation, report digest, and `[injected fault]` when it came from a drill.
2. Open the report named in the signal (`S/monitoring/reports/`). Check `subject`, the breached `checks`, and which `windows` breached. Errors: `error_kinds` (`InjectedFaultError` is a drill, anything else is real). Latency: compare the subject's p95 with the reference's. Disagreement: compare the two `output_mix` rows.
3. Decide what kind of problem it is. A breach on the **active** release after an activation is a product incident: roll back. A breach on a **shadow** candidate means "do not activate", and the product is unaffected.

**Collect safe evidence.** Only `status` output, the report JSON and the operator log. They hold no frames, landmarks, case ids or subjects. Do not attach session recordings or raw console logs: on a perception branch failure the development console prints a traceback with local variables, including landmark arrays. The VG-04 evidence logs drop those blocks and count them.

**Reproduce the alarm.** Rerun the same replay: `shadow-replay --source video --video <clip> --state-dir S --against-previous` (or `--candidate REF`). Same clip, same releases, same policy. Windows and gesture counts reproduce exactly. Latency reproduces to within run-to-run noise. Object-detector boxes and confidences can differ between runs, so they are not compared (see Results).

**Interpret the thresholds.** Read `value`, `limit` and `denominator` together. A breach with a denominator near 20 is weak; a thin window says `insufficient_support`, not ok. Disagreement on an unlabeled replay says the releases differ, not which one is right; for quality, run the labeled replay (`--source heldout`). An injected fault reports both numbers: compare `injected` with the observed error rate and p95.

**Decide and roll back.**
```powershell
uv run python scripts/model_release.py ack --state-dir $S --signal 1 --decision rollback --note "<why>"
uv run python scripts/model_release.py status --state-dir $S          # read the generation
uv run python scripts/model_release.py rollback --state-dir $S --namespace fixture-staging `
  --expected-generation 2 --operation-id rb-incident-1 --signal 1
```
The rollback event records the signal id, its report digest and its reasons. A retry with the same operation id must cite the same signal.

**Verify.** Running sessions keep their release (VG-03). Start a **new** staging session and check that it binds the previous release and comes back healthy: `shadow-replay --source video --video <clip> --state-dir S` (or `probe-session`), then `status`.

## The adverse-case drill

One command runs the whole incident in a disposable environment. It takes about 2 minutes here: 3 sessions of 300 frames each through the full pipeline.

```powershell
uv run python scripts/model_release.py make-clip --segment victory.jpg:20 --segment blank:5 `
  --segment pointing_up.jpg:20 --segment victory.jpg:15 --out data/sample_videos/vg04-replay.mp4
uv run python scripts/model_release.py drill --video data/sample_videos/vg04-replay.mp4 --fresh
```

* Prerequisites: `uv sync --extra ml --group dev`, the native models (`scripts/download_models.py`), and the two MediaPipe test images `https://storage.googleapis.com/mediapipe-assets/victory.jpg` and `.../pointing_up.jpg` (Apache-2.0; SHA-256 `84cb8853…5764` and `ecf8ca26…e36e`). Any clip with a hand works; the counts will differ.
* Steps: fixture releases and gate evidence, then bootstrap `baseline-1`. A shadow replay of `candidate-pass-1` (healthy). Activate it: the incident window opens. A new session on the candidate, with the fault injected into its predict calls (default `--latency-ms 25 --error-every 4`), watched against the previous release. Alarm and signal. Decision. Explicit rollback citing the signal. A new session on `baseline-1` (healthy) closes the window. Exit 0 only when the incident was detected and the recovery verified.
* Practice variations: `--error-every 0 --latency-ms 25` (latency only), `--latency-ms 0 --error-every 10` (10% errors), `--latency-ms 3 --error-every 0` (below the 5 ms floor: no alarm, and the drill exits 1). The fault is injected only by these replay helpers, never by the server.
* `--fresh` replaces an earlier drill directory only if it is a staging directory (it holds `state.sqlite3`).

## Results (2026-12-12 UTC)

Logs in [evidence/VG-04](evidence/VG-04/). One Windows 11 laptop (i5-1240P CPU) with the real native models. The offline replays are labeled. The staging replays use the fixture releases and the 300-frame replay clip from the drill section.

**Offline replays** ([offline.log](evidence/VG-04/offline.log)). The shadow candidate is the subject.

| Shadow vs active | Samples (windows) | Disagreement | Quality, active / shadow | Health, exit |
|---|---|---|---|---|
| fixture `candidate-pass-1` vs `baseline-1` | 120 pairs (3) | 0 / 120 | accuracy 1.000 / 1.000 | healthy, 0 |
| fixture `candidate-degraded-1` (peace and middle finger swapped) | 120 (3) | 24 / 120 (20.0%). Only w01 breaches (48%), because the cohort is ordered by shape | accuracy 1.000 / 0.800; middle-finger recall 1.000 / 0.000 (n = 12) | watch, 8 |
| fixture `candidate-pass-1`, first 45 cases | 45 (1) | 0 / 45 | 1.000 / 1.000 | insufficient_evidence, 7 (45 < 60 samples, 1 supported window) |
| held-out `gesture-mlp@…-t055` vs `p3-2026-12-06` | 233,291 (47 of 5,000) | 232 (0.10%) | accuracy 0.990 / 0.990; middle finger P 0.995 / 0.992, R 0.968 / 0.969 (n = 4,845) | healthy, 0 |
| held-out `gesture-mlp@…-t065` vs `p3-2026-12-06` | 233,291 (47) | 300 (0.13%) | accuracy 0.990 / 0.990; middle finger P 0.995 / 0.996, R 0.968 / 0.966 | healthy, 0 |

The three held-out releases share one model artifact (`5903c853…`) and differ only in per-class thresholds, so their disagreement is abstention moving: 1,209 abstained hands under p3, 977 under t055 and 1,509 under t065 (+0.13 points; the limit is 5).

**Shadow on vs off** ([side-effects.log](evidence/VG-04/side-effects.log)). The degraded candidate runs as the shadow under `exam_strict`, whose `rude_gesture` rule alerts on a middle finger held for 1 s.

| Session | Overlay gestures | Alerts | Product stream SHA-256 |
|---|---|---|---|
| shadow on (degraded candidate) | peace 175, point 100 | 1 (`absent`, during the blank wall) | `f0268496…` |
| shadow off | same | same | `f0268496…` |
| shadow off again (control) | same | same | `f0268496…` |
| the degraded release as **active** (separate environment) | middle_finger 175, point 100 | 5 (`absent`, `rude_gesture`) | `936239a8…` |

Meanwhile the shadow report alarmed: disagreement 175 / 275 (63.6%), first breaching windows w00 and w01, raised at 10.0 s of replay time; signal #1 was written and the exit code was 6. The last row shows that the comparison can see a gesture change: the same release driving the session raises `rude_gesture` alerts. That row's own report says healthy because, without a reference release, only the error rate is checked.

**Detector floats.** In this run the two shadow-off sessions had different detector-geometry digests (the `CONTROL` line). In an earlier run of the same evidence script, the shadow-off sessions matched and the shadow-on session differed, so a single comparison cannot settle it. A diagnostic with no shadow and no session ([detector-repro.log](evidence/VG-04/detector-repro.log)) ran the detector 80 times on one frame in one process. The first 19 predictions gave one result and the rest another: a weak `person` box went from confidence 0.4692 to 0.4170. That is why the product comparison leaves box corners and confidences out. Labels, counts and track ids stay in.

**Drill** ([drill.log](evidence/VG-04/drill.log); condensed view [VG-04-drill.png](evidence/VG-04/VG-04-drill.png), rendered from the logs, not a window capture). The fault is injected into `candidate-pass-1`: +25 ms per call, and every 4th call fails.

| UTC | Step | Result |
|---|---|---|
| 09:52:17 | setup | gate PASS for `candidate-pass-1` (fixture evidence); bootstrap `baseline-1`, generation 1 |
| 09:52:17 | pre-activation shadow | `baseline-1` active, the candidate shadowed (no fault yet): 275 pairs, 0 disagreement, p95 about 1.6 ms on both sides: **healthy** |
| 09:52:45 | activate | generation 1 → 2. The incident window opens |
| 09:52:45 | incident session | a new session binds `candidate-pass-1` (load #2). Active errors 68 / 275 (24.7%; injected 25%). p95 26.7 ms vs 1.2 ms for the previous release (delta 25.46 ms; injected 25). **Alarm** on `active_error_rate` and `latency_p95`, windows w00 and w01, raised at 10 s of replay time. Signal #1 |
| 09:53:25 | decision | decision #2: roll back for signal #1 |
| 09:53:25 | rollback | generation 2 → 3, back to `baseline-1`. The event cites signal #1 and its report digest |
| 09:53:25 | verification | a new session binds `baseline-1` (load #3) and observes peace 0.9523: 0 errors, **healthy** |
| 09:53:44 | end | recovered, exit 0 |

The incident window ran from 09:52:45Z to 09:53:44Z: 59.4 s monotonic. Most of that is two 300-frame replay sessions, and the signal is written only when the incident session ends (see Limits). It is a drill on one machine, not a response-time SLO. During the incident the injected failures reached the product as missing gestures: overlay peace 132 and point 75 instead of 175 and 100, with 68 hands-branch failures. A failing release would look the same.

## Limits

* Replays only: no live, continuous monitor runs inside the API. A staging replay evaluates the windows when its session ends, so the signal is written then, while `raised_at_replay_s` says where in the replay the alarm condition was met.
* One host. The operator log is an append-only JSONL file beside the staging state, for a single operator at a time.
* The staging evidence uses the fixture releases (test-only). They show control and side-effect behavior, not gesture quality. Held-out quality comes from the offline replay.
* The video replay is unlabeled (no quality), and its clip is built from two still images, so it is easy to read, not representative footage.
* The side-effect comparison leaves the detector's floats out (see Results). If that run-to-run variation ever moved a box across the confidence threshold, the product stream would differ even with the shadow off. The `--control` run tells that case apart from a real side effect.
* Without a reference release (no shadow and no `--against-previous`), only the error rate is checked. A wrong but error-free release reads as healthy; quality is the gate's job before activation.
