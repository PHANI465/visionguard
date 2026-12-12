# Paired evaluation and release gate (VG-02)

Code: `backend/model_release/{schemas,store,evaluate,gate,fixture_models}.py`. CLI: `scripts/model_release.py`. Policy: [`backend/model_release/policies/gate_v1.json`](../../backend/model_release/policies/gate_v1.json).

## Records (all reject unknown fields; `schema_id` names the version)

| Record | `schema_id` | Binds |
|---|---|---|
| Release manifest | `vg-gesture-manifest/1` | `model_id@version`; artifact `{format npz-gesture-mlp/1, sha256, bytes ≤ 32 MiB}`; `feature_schema vg-hand-features-62/1`; label schema (classes, classes SHA-256, spec label-map SHA-256); thresholds; `test_only`; provenance. Digest = canonical JSON SHA-256. |
| Gate policy | `vg-gesture-policy/1` | spec digest; supported cohort → mode; support per mode; quality drops; latency ratio and gated modes; what a pass authorizes per mode. |
| Evaluation report | `vg-gesture-eval-report/1` | spec ref, policy SHA-256, mode, cohort summary + digest, both arms (manifest + its digest, scored identity, metrics, fine slices, predictions SHA-256, failed cases and first ids), interleaved timing, environment, origin commit. |
| Gate decision | `vg-gesture-gate/1` | decision, reasons, every check with values, report/policy/spec/cohort digests, baseline and candidate refs + manifest digests, `authorizes` (pass only). |

## Store

`models/releases/` by default (git-ignored). `artifacts/sha256/<hex>.npz` is write-once and read-only, and `manifests/<model_id>/<version>.json` is immutable: re-registering identical content is a no-op, while different content under a ref is refused. `resolve()` serves only from the store and refuses symlinks, paths outside the store, size or digest mismatches, files that don't load, and models that fail validation. Validation covers 62-feature `mean`/`std`, chained layer shapes, finite values, positive `std` and temperature, classes and label map as declared, and a finite output of shape (1, classes) summing to 1 on a known hand. Thresholds come from the manifest, so a config change is a new release with the same artifact bytes.

## Gate (pure function of report + policy + spec)

Precedence: **rejected** > **fail** > **insufficient_evidence** > **pass**.

| Check | Status on failure |
|---|---|
| identity: spec/policy digests, supported cohort and mode, manifest digest = content, scored artifact/thresholds/classes = manifest, label map = spec, every case scored, test-only only on fixture, same feature schema | rejected |
| finite_metrics: macro F1, critical precision/recall/denominator present and finite (null allowed only for zero denominators); timing finite | rejected |
| failed_cases: any case without valid output in either arm | fail |
| cohort_support: per-label true counts and predicted-critical counts vs policy | insufficient |
| macro_f1 / critical_precision / critical_recall: candidate drop vs limit (0.01 / 0.01 / 0.02) | fail (insufficient if undefined) |
| latency_p95: candidate p95 ÷ baseline p95 ≤ 1.10, interleaved in one process; **gated only in held-out mode** | fail; insufficient if not measured; `not_gated` on fixture |

An artifact that cannot be scored (missing, corrupt, incompatible, unregistered) produces a `rejected` decision with check `artifact` and **no report**: a different failure from a measured regression.

## CLI and exit codes

```powershell
uv run python scripts/model_release.py fixture-models                       # registers the 3 fixture models
uv run python scripts/model_release.py register --artifact models/hand_gestures.npz --model-id gesture-mlp --version p3-2026-12-06 [--min-confidence 0.6 --middle-finger-confidence 0.8] [--test-only] [--provenance K=V]
uv run python scripts/model_release.py evaluate --mode fixture|heldout --baseline ID@V --candidate ID@V [--timing] --out result.json
uv run python scripts/model_release.py gate --result result.json            # recompute and compare
```

`evaluate` writes `{"report": …|null, "decision": …}` and exits 0 pass, 2 fail or insufficient_evidence, 3 rejected. `gate` exits 1 when the recomputed decision differs from the stored one.

## VG-02 results (2026-12-12 UTC, i5-1240P laptop)

| Run | Baseline → candidate | Decision | Key values | File |
|---|---|---|---|---|
| fixture pass | `gesture-fixture@baseline-1` → `candidate-pass-1` | **pass**, authorizes `fixture-staging` | all drops 0; latency not gated (ratio 0.996) | [fixture-pass.json](evaluations/VG-02/fixture-pass.json) |
| fixture degraded | `baseline-1` → `candidate-degraded-1` (test-only) | **fail** | macro F1 1.000→0.750; middle_finger P 1.000→0.000 (12 predicted), R 1.000→0.000 (12 true) | [fixture-degraded.json](evaluations/VG-02/fixture-degraded.json) |
| corrupt artifact | `baseline-1` → `candidate-pass-1` with one bit flipped in its stored bytes | **rejected**, no report | "artifact bytes do not match their digest" | [fixture-corrupt.json](evaluations/VG-02/fixture-corrupt.json) |
| held-out, lenient config | `gesture-mlp@p3-2026-12-06` → `@p3-2026-12-06-t055` (0.55/0.75, same bytes) | **pass**, authorizes `staging` | macro F1 0.98327→0.98330; mf P 0.9947→0.9924 (4,717→4,732 predicted), R 0.9684→0.9692; abstention 0.0052→0.0042; p95 1,421→1,438 µs, ratio 1.012 | [heldout-t055.json](evaluations/VG-02/heldout-t055.json) |
| held-out, strict config | `@p3-2026-12-06` → `@p3-2026-12-06-t065` (0.65/0.85, same bytes) | **pass**, authorizes `staging` | macro F1 0.98327→0.98274; mf P 0.9947→0.9955 (4,699 predicted), R 0.9684→0.9655; abstention 0.0065; p95 1,314→1,305 µs, ratio 0.994 | [heldout-t065.json](evaluations/VG-02/heldout-t065.json) |

Every stored decision was recomputed with `gate` and matched ([logs](evidence/VG-02/)). The held-out candidates are **configuration changes** (thresholds on the identical artifact `5903c853…`), not new models; no retrained export exists yet. Interleaving works as intended: the baseline's p50 was 941 µs in one run and 384 µs in the next (machine state), but both p95 ratios stayed within 1.2% of 1.0.

## Limits

* The fixture models are fit on the fixture's own shapes (the features are rotation and scale invariant, so the authored variants collapse). They prove control flow, never quality.
* Held-out support is large (≥ 4,583 per fine class), but a 0.01 tolerance on ~4,700 critical predictions is roughly ±47 hands; confidence intervals are not computed (the small-sample interpretation is the policy's support floor).
* Timing gates are this-machine-only and need same-process interleaving; the CI suite checks report shape and gate logic with synthetic timings.
