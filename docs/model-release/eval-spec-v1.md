# Gesture evaluation spec, revision 1 (frozen 2026-12-11)

Machine-readable source: [`backend/model_release/specs/eval_v1.json`](../../backend/model_release/specs/eval_v1.json). Its canonical digest (sorted compact JSON, SHA-256) is **`e237a6dffb5d17f226fc5be1a6cbed946f93b3ccefcfc6c1b13aa894faf85887`**, printed and stored by every baseline run. Any change is a new revision and a new file; revision 1 is not edited.

## Label map

Scored on the `HandGesture` value the signals and rules consume, via `backend.hands.learned.TO_GESTURE` (a test pins the spec to it):

| Label | HaGRIDv2 fine classes |
|---|---|
| `open_palm` | palm, stop (+stop_inverted), four |
| `fist` | fist |
| `point` | one, point |
| `peace` | peace (+peace_inverted), two_up (+two_up_inverted) |
| `thumb` | like, dislike |
| `middle_finger` | middle_finger |
| `pinch` | ok |
| `other` | every other class, including `no_gesture`, `call`, two-handed signs |

**Critical label: `middle_finger`.** It is the only gesture that raises an alert by itself (exam_strict `rude_gesture`) and already needs 0.8 confidence.

## Evidence modes

| Mode | Input | What it may claim |
|---|---|---|
| fixture | `gesture-fixture-v1`: 120 authored cases, 10 shapes × 3 in-plane rotations × 2 sides × 2 aspects, world + image landmarks (no people) | Control path and determinism. Never quality. Runs in CI. |
| held-out | HaGRIDv2 test split from the training cache, minus subjects also in train/val (233,291 hands, 4,105 subjects) | Paired gesture-only inference quality on real landmarks of unseen subjects. Not end-to-end. |
| staging drill | fixture or a named replay set | Deployment control only (VG-03/04). |

## Split rules

1. Held-out cases come only from HaGRID's subject-disjoint test split; a test hand whose subject id also appears in train or val is excluded (v1 cache: 2 subjects, 24 hands).
2. Training, epoch choice, temperature fitting and threshold tuning may use train and val only. Test labels never feed a selection decision.
3. Case order is cache row order after exclusion; case id = `hagrid-row-<row>` bound to the cache SHA-256. The cohort digest covers ids, labels, fine classes, groups, aspects and landmark bytes.
4. Held-out frame aspect is the training-time estimate 0.94 (HaGRID gives no image size).

## Metrics and slices

* Per label: support, predicted count, tp, precision (null if nothing predicted), recall (null if no support), F1.
* Macro F1 over labels with support > 0 (the list is stored). Accuracy. Critical precision and recall **with their denominators**.
* Abstention rate: the top class maps to a gesture but is under its threshold, so the hand reports `other`. Fallback rate: scored by rules because the artifact was missing (0 offline by construction).
* Required slice: label. Informational: fine class (label recall per HaGRID class). Minimum slice support 20; smaller slices are flagged `too_small`.
* **No condition slices.** The cache has no lighting, angle or distance metadata, so none may be reported.

## Release policy (proposed here, pinned by VG-02 before scoring any candidate)

| Check | Proposal | Blocks |
|---|---|---|
| Identity | manifest, artifact, threshold config, cohort and policy digests match; metrics finite | yes |
| Support | ≥ 20 true per required label; ≥ 20 predicted `middle_finger` when precision gates | yes (`insufficient_evidence`) |
| Macro F1 | candidate ≥ baseline − 0.01 | yes |
| Critical precision | drop ≤ 0.01 | yes |
| Critical recall | drop ≤ 0.02 | yes |
| Latency | gesture-only p95 ≤ 1.10 × baseline, same session, same machine | yes |
| Accuracy, fine-class recall, abstention | reported | no |

Decisions: `pass`, `fail`, `insufficient_evidence`. A fixture pass authorizes fixture staging only.

## Timing protocol

* Boundary: `GestureModel.predict(landmarks, aspect)` for one hand (features, mirror average, MLP, thresholds): the call the live backend makes per hand. Excludes decoding, the MediaPipe hand landmarker and the rest of the pipeline.
* `time.perf_counter_ns` per call; 1,000 cases (first rows of `default_rng(20261211)` permutation), 200 warm-up calls, 5 repeats = 5,000 samples; p50/p95/p99/mean in µs.
* Threads not pinned; BLAS library and thread count recorded per run. Comparable only on the same CPU/OS/Python/numpy/BLAS/threads **in the same session**. VG-01 observed p95 move between 756 and 1,613 µs across seven runs on one laptop within 10 minutes (see [baseline](baseline/README.md)), so VG-02 should interleave baseline and candidate timing in one process rather than compare separate runs.
* CI checks only the timing report's shape; hosted-runner numbers are diagnostics, never a gate.
