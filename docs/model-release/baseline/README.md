# VG-01 baseline (measured 2026-12-12 UTC)

Spec `vg-gesture-eval` r1 (`e237a6dffb5d17f2…`). Runner: `scripts/model_release.py baseline`, from the VG-01 phase working tree on top of `c5246305` (the reports say `c5246305…+dirty` because the runner was not yet committed; it is published in the VG-01 commit). The scored code, `backend/hands/`, is unchanged from `c5246305`.

## Identities

| Item | Identity |
|---|---|
| Learned artifact | `hand_gestures.npz`, 216,872 bytes, SHA-256 `5903c8530f535532178ca01bf84186e4bb2a7bfe0c8c1bdc86a6d27c4612655a`; 62→256→128→31, temperature 1.0868; trained 2026-12-06 by `scripts/train_gestures.py` (P3). Not in git (`models/` is ignored); its arrays are bit-identical to the committed `frontend/public/models/hand_gestures.web.json` (SHA-256 `6b8aec7a…`). |
| Thresholds | `LearnedGestureThresholds()` = min 0.6, middle_finger 0.8; SHA-256 `5c321ce7…` |
| Loader | `backend/hands/learned.py`, LF SHA-256 `da96a06b…` |
| Rules reference | `rules:joint-angle`, `backend/hands/gestures.py` LF SHA-256 `d37cb17a…` |
| Fixture cohort | `gesture-fixture-v1`, 120 cases, digest `c7cf885030710726e67cab657af791a6eb8b18e9187a50824e74d1d6198812aa` |
| Held-out cohort | `hagrid2-test-v1`, 233,291 cases, 4,105 subjects, digest `273f098c79d38f0c6f659debb81103d5d711ba0b01a6a96672873d3e424e7392`; cache `landmarks.npz` SHA-256 `c6a1162d…`, built from `annotations.zip` SHA-256 `ca27a177…` (HaGRIDv2, CC BY-SA 4.0). 24 overlap hands excluded. |

## Held-out (real landmarks, gesture-only): newly measured

[`heldout-v1.json`](heldout-v1.json), results SHA-256 `30645fcd…` (identical in all 7 runs).

| Label | Support | Predicted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| open_palm | 24,556 | 24,625 | 0.991 | 0.993 | 0.992 |
| fist | 4,877 | 4,801 | 0.989 | 0.974 | 0.981 |
| point | 9,526 | 9,263 | 0.966 | 0.939 | 0.952 |
| peace | 24,699 | 24,549 | 0.995 | 0.989 | 0.992 |
| thumb | 9,872 | 9,808 | 0.983 | 0.976 | 0.979 |
| **middle_finger** | **4,845** | **4,717** | **0.995** | **0.968** | 0.981 |
| pinch | 4,989 | 5,001 | 0.994 | 0.996 | 0.995 |
| other | 149,927 | 150,527 | 0.991 | 0.995 | 0.993 |

Accuracy 0.990, macro F1 0.983, abstention 0.005, fallback 0. Every label and every one of the 31 fine classes has support ≥ 4,583. No condition slices (no metadata).

**Historic vs new.** The P3 report (2026-12-06) gave 99.0% mapped accuracy and middle_finger P 0.995 / R 0.968 on 233,315 test hands. VG-01 reproduces the same per-label figures through the current loader on 233,291 hands (overlap subjects removed); middle_finger support is unchanged. The résumé-level numbers are therefore confirmed for gesture-only inference on HaGRID test subjects, and **only** for that: no end-to-end, live-camera or exam-footage claim follows from them.

## Timing (gesture-only `GestureModel.predict`, µs)

12th Gen Intel Core i5-1240P (16 logical), Windows 11, Python 3.11.14, numpy 1.26.4, OpenBLAS 0.3.23 (16 threads, not pinned). 1,000 cases × 5 repeats = 5,000 samples, 200 warm-up calls each run.

| Run (UTC) | p50 | p95 | Log |
|---|---:|---:|---|
| 04:45:33 | 422.2 | 1,612.6 | [earlier runs](../evidence/VG-01/heldout-timing-earlier-runs.log) |
| 04:48:44 | 374.7 | 1,348.2 | same |
| 04:48:56 | 430.8 | 1,383.1 | same |
| 04:49:08 | 381.1 | 1,258.2 | same |
| 04:53:16 (committed report) | 414.6 | 816.7 | [heldout.log](../evidence/VG-01/heldout.log) |
| 04:53:26 | 408.4 | 756.4 | [heldout-timing-2.log](../evidence/VG-01/heldout-timing-2.log) |
| 04:53:36 | 419.9 | 773.8 | [heldout-timing-3.log](../evidence/VG-01/heldout-timing-3.log) |

p50 is stable (375–431 µs); p95 halves between the two groups of runs with the same code and inputs (laptop power state is the likely cause, not measured). A 1.10× p95 gate is only meaningful for baseline and candidate timed interleaved in one process. These numbers are for this laptop only; the 150 ms full-pipeline budget is a different boundary and is not compared.

## Fixture (authored, control path): not a quality result

[`fixture-v1.json`](fixture-v1.json), results SHA-256 `4a85b5ce…` (identical across runs: [fixture.log](../evidence/VG-01/fixture.log), [fixture-repeat.log](../evidence/VG-01/fixture-repeat.log)).

| Arm | Accuracy | Macro F1 | middle_finger P (pred) | R (true) | Abstention |
|---|---:|---:|---:|---:|---:|
| learned (`5903c853…`) | 0.200 | 0.042 | n/a (0) | 0.000 (12) | 0.300 |
| rules | 1.000 | 1.000 | 1.000 (12) | 1.000 (12) | 0 |

The rules score 100% because the authored geometry is the same kind of idealized shape their thresholds were written for. The learned model calls almost every authored hand `no_gesture`/`other`: parallel, unspread synthetic fingers are far from HaGRID's real hands (a spread-finger variant tried during VG-01 improved this only partly and was not adopted, to avoid tuning the fixture to the model). Six of the eight fixture labels have 12 cases (< 20, flagged). The fixture proves the scorer, identities and determinism; VG-02's fixture pass/fail pair must compare arms against each other on it, not against these absolute values.

## Reproduce

```powershell
uv sync --extra ml --group dev
uv run python scripts/model_release.py make-fixture            # rewrites the committed fixture byte-for-byte
uv run python scripts/model_release.py baseline --mode fixture --arm learned=models/hand_gestures.npz --arm rules --out fixture.json
# held-out needs data/training/hagrid/landmarks.npz (scripts/train_gestures.py builds it from annotations.zip)
uv run python scripts/model_release.py baseline --mode heldout --arm learned=models/hand_gestures.npz --timing --out heldout.json
```

Expected: results SHA-256 `4a85b5ce…` (fixture) and `30645fcd…` (held-out) when the artifact, cache and loader digests above match. Timing differs by machine and session.
