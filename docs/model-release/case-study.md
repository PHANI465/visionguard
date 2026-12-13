# Case study: releasing and rolling back a gesture model (VG-01 to VG-05)

VisionGuard runs a small gesture classifier (a NumPy MLP over MediaPipe hand landmarks) on the server, on the CPU. A rude-gesture rule depends on it. This project added a release workflow around that model: compare a candidate with the baseline, block a regression, activate the candidate on an isolated staging environment, watch it, and roll back. Every step is auditable, and it is clear which release each new session actually ran.

**Short version.** A candidate becomes active only if a pinned gate policy passes on paired evidence and the evidence names the release that is active right now. Activation and rollback each move a pointer and write an audit event in one SQLite transaction. A new session binds the active release when its perceptor is built, so rollback reaches new sessions only. A shadow replay watches a release against another on the same input, without touching product output. In the drill, an injected fault alarmed after two 5-second windows, the operator rolled back citing the signal, and the next session ran the baseline again. VG-05 reproduced that path from a fresh clone of `main`, and re-measured the real held-out comparison.

## Two kinds of numbers

Keep these apart: one describes the application, the other the release workflow.

**Application metrics** (from the [README](../../README.md#results), measured before this project; not release evidence):

| Measure | Value | Status in this project |
|---|---|---|
| Gesture model, HaGRIDv2 held-out subjects | 94.4 % over 31 classes, 99.0 % on the 8 used | the 8-label figure re-measured as 0.990 on 233,291 hands in VG-01, VG-02 and VG-05 (VG-05's predictions identical to VG-02's); the 31-class figure was not re-measured |
| Rude-gesture precision / recall | 0.995 / 0.968 | re-measured, same (VG-01, VG-02, VG-05) |
| Latency per frame, p95 (full pipeline) | 128 ms, budget 150 ms | **not** re-measured; a different boundary from the gesture-only timings below |
| Activity accuracy (leave-one-clip-out) | 90.6 % | out of scope |

**Release metrics** (this project). Each number carries its evidence mode: **fixture** (authored data, proves control flow, never quality), **measured** (real held-out landmarks, paired inference) or **staging drill** (real session path, fixture releases, sometimes an injected fault).

| Result | Mode | Value |
|---|---|---|
| Good fixture candidate | fixture | gate **pass**, all quality drops 0 |
| Bad fixture candidate (peace and middle finger swapped) | fixture | gate **fail**: macro F1 1.000 → 0.750, middle-finger P and R 1.000 → 0.000 (n = 12); activation refused, pointer unchanged |
| Threshold candidate t055 (0.55/0.75) vs p3 (0.6/0.8), same artifact | measured | **pass**: macro F1 0.98327 → 0.98330; middle-finger P 0.9947 → 0.9924 (4,717 → 4,732 predicted), R 0.9684 → 0.9692 (4,845 true); gesture-only p95 ratio 0.997 (VG-05) |
| Threshold candidate t065 (0.65/0.85) | measured | **pass**: macro F1 0.98327 → 0.98274; P 0.9947 → 0.9955, R 0.9684 → 0.9655; p95 ratio 1.005 (VG-05) |
| Drill: fault injected into the active candidate (+25 ms per call, every 4th call fails) | staging drill | alarm on error rate (24.7 % observed vs 25 % injected) and p95 latency (+25.4 to +25.6 ms observed over four runs vs +25 ms injected), raised at 10 s of replay time; rollback; next session on the baseline, healthy |
| Incident window, activation to verified recovery | staging drill | 59.4 s (VG-04), 65.6 and 65.8 s (VG-05): two 300-frame replay sessions on one laptop, not a response-time SLO |

The held-out candidates are **configuration** changes (per-class thresholds on the identical artifact `5903c853…`). No retrained model was made, so the gate has never compared two different sets of weights on real data.

## The staging shape that actually ran

It is a single-host staging environment, not a traffic-split canary. There was no production traffic and no live API process. The pieces:

* **One directory per environment**: a content-addressed release store (immutable manifests, read-only artifacts named by SHA-256) and one SQLite file (pointer, append-only events, refusals, session loads). Off by default: with `RELEASE_STAGING_DIR` unset, the server selects gestures exactly as before.
* **Mutations by CLI only**: `bootstrap`, `activate`, `rollback`, each with an expected generation and an operation id.
* **Sessions through the server's own path.** `probe-session` and `shadow-replay` call `PipelineManager.start` with the default perceptor factory, as `POST /sessions` does, on a 300-frame clip at 5 fps with the real MediaPipe and YOLO models. The API path itself (`/readyz`, `503 release_not_ready`) is covered by TestClient tests, not by a running server.
* **Shadow replay**: the active release drives the session; the shadow release gets the same landmarks and feeds only an aggregator (counts, rates, latency reservoirs). Offline, the same comparison runs over a frozen landmark cohort.
* **Namespaces**: `fixture-staging` takes fixture-evidence passes and test-only releases; `staging` takes held-out passes only. Every activation so far was in `fixture-staging`. The two measured candidates authorize `staging`, but no `staging` environment was ever activated.

## Data

| Data | Size | Used for | Notes |
|---|---|---|---|
| `gesture-fixture-v1` (authored) | 120 hands, 8 labels | CI, gate control flow | 6 of 8 labels have 12 cases, below the 20-case slice floor |
| `hagrid2-test-v1` (HaGRIDv2 test-split landmarks, no images) | 233,291 hands, 4,105 subjects | measured gate and offline shadow | CC BY-SA 4.0; 24 hands of 2 subjects that also occur in training excluded; no lighting or angle metadata, so no condition slices |
| Replay clip | 300 frames | staging sessions and the drill | built from two MediaPipe test images (a hand on a plain wall, Apache-2.0), not committed |

No camera, recordings, faces or subject identifiers were used, and none appear in the evidence.

## The guardrail

Activation trusts no stored verdict. It requires:

1. **Recomputing the gate.** The evidence file's report is re-scored under the pinned policy `gate_v1` (`34b77845…`). Precedence: rejected (identity, schema or artifact problems) > fail (a measured regression) > insufficient evidence > pass. Limits: macro F1 may drop at most 0.01, critical precision 0.01, critical recall 0.02, and gesture-only p95 may grow at most 1.10× (timed interleaved in one process, held-out only).
2. **The right target**: the pass authorizes this namespace and names this candidate. Its `baseline_manifest_sha256` must equal the release that is active now, so evidence measured against an older baseline cannot promote anything.
3. **Compare-and-set on the generation.** A stale writer is refused and the refusal is recorded.
4. **The same operation id returns the original event.** A retry after a timeout cannot apply twice.
5. **Artifact re-verification** (digest, shape and value checks, one smoke inference) before the pointer moves.

After activation, the monitor policy `monitor_v1` raises an **alarm** only after 2 consecutive 5-second windows breach with at least 20 samples each. The latency check needs both 1.5× and +5 ms, because per-call timings are about a millisecond and a single scheduler preemption is several. Quality never triggers an alarm; that is the gate's job.

## Failures that changed decisions

**OpenVINO detector floats are not repeatable** (VG-04). The plan was to prove that the shadow has no side effects by comparing everything a session emits with the shadow on and off. The detector's box geometry differed between two identical shadow-off runs, and in an earlier run the shadow-on run was the odd one out. A diagnostic with no shadow and no session ran the detector 80 times on one frame in one process. The first 19 calls returned one result and the rest another: a weak `person` box moved from confidence 0.4692 to 0.4170. **Decision:** the product comparison keeps labels, counts, track ids and gestures but leaves detector box corners and confidences out, and a `--control` run (shadow off twice) separates pipeline noise from a real side effect. VG-05 reproduced the result: the same clip gave the same product-stream digest (`f0268496…`, and `0ed5a4d6…` for the faulted session) as VG-04, hours later and in a fresh clone.

**Content-addressed identities broke on Linux** (VG-03). The fixture artifacts are pinned by SHA-256. On Linux they hashed differently, because a zip archive's "made by" OS byte is 0 on Windows and 3 on Linux. **Decision:** pin that byte when writing artifacts (`95ee0ef`), and run the model-release suite on Linux before every publication.

**Editing the perception package stales cached data** (VG-03). A first version added a keyword to `DefaultPerceptor`. `perception_fingerprint` hashes that package's source, so every cached recording went stale and 13 real-model tests failed. **Decision:** release code subclasses the perceptor from outside `backend/perception/` and never edits it.

## The rollback boundary

* **What rollback does**: one transaction moves the pointer from the active release to the previous one and appends an event. If an operator signal is cited, the event records that signal's id, report digest and reasons. The previous artifact must still verify. Rollback is one step only; going forward again needs new evidence measured against the then-active release.
* **What it reaches**: sessions started after the commit. A running session keeps the model it bound at construction until it ends, including through branch recovery. To move it, stop it and start a new one. This keeps every session's output attributable to exactly one release; the cost is that rollback does not rescue sessions already running.
* **What it does not touch**: session data and alerts already emitted, the default (non-staging) server path, and the browser demo model, which is a separate file.
* **Code rollback**: each phase is one revertable commit. With the setting unset, nothing in the default path imports the release package.

## One implementation tradeoff: SQLite instead of a registry service

The pointer and its audit event commit in one `BEGIN IMMEDIATE` transaction in a local SQLite file, so they cannot disagree, and stale or repeated writes are cheap to detect. A registry service such as MLflow (aliases over versioned artifacts) was the design reference. It would have added a service to run, and it would still have needed our own binding of gate evidence to the expected baseline and generation. The price of the file: one host, a local disk (SQLite locking is unreliable on network shares), and CLI-only mutations. Several uvicorn workers can share the file through SQLite locking, with a 10-second writer wait.

## Reproduce it (VG-05, from a fresh clone of `main`)

Real-model prerequisites: the native MediaPipe and YOLO weights and the two MediaPipe test images. A Windows run took about 2 minutes for the drill.

```bash
git clone https://github.com/PHANI465/visionguard.git && cd visionguard
uv sync --extra ml --group dev
uv run python scripts/download_models.py            # hand, pose, face landmarkers, YOLO IR, CLIP
curl -o data/sample_videos/victory.jpg https://storage.googleapis.com/mediapipe-assets/victory.jpg
curl -o data/sample_videos/pointing_up.jpg https://storage.googleapis.com/mediapipe-assets/pointing_up.jpg
#   sha256 84cb8853…5764 and ecf8ca26…e36e; data/sample_videos/ is git-ignored, so reports keep a clean origin commit
uv run python scripts/model_release.py make-clip --segment data/sample_videos/victory.jpg:20 --segment blank:5 \
  --segment data/sample_videos/pointing_up.jpg:20 --segment data/sample_videos/victory.jpg:15 \
  --out data/sample_videos/vg04-replay.mp4              # sha256 092f267c…1955 on Windows, as in VG-04
uv run python scripts/model_release.py drill --video data/sample_videos/vg04-replay.mp4 --fresh
```

Exit 0 means the drill detected the incident, rolled back and verified recovery. The step-by-step version (load the baseline, score both candidates, refuse the bad one, activate the good one, a new session, the faulted shadow session, decision, rollback, a fresh session) is in [evidence/VG-05/reproduction.log](evidence/VG-05/reproduction.log) with every command and exit code. VG-05 copied the weights from the local `models/` folder instead of downloading them; the hand landmarker hash matches VG-01's.

**Which checks use real models or real data:**

| Check | Real native models | Real data | Where it runs |
|---|---|---|---|
| `pytest tests/test_model_release` (gate, store, staging, shadow, CLI) | no: stand-in landmarkers, synthesized clips | no: authored fixture | CI on every push |
| `evaluate --mode heldout`, `shadow-replay --source heldout` | no (gesture model only) | yes: HaGRIDv2 landmarks | local only: the cache is not in git |
| `probe-session`, `shadow-replay --source video`, `drill` | yes: MediaPipe and YOLO | no: a clip of two test images | local only |
| `pytest -m models` (existing nightly job) | yes | partly: clip tests skip in CI without the sample clips | nightly CI; does not cover the release package |

## Verification

**Actions for VG-01 to VG-04.** The five local commits were published by one push. Actions runs on the pushed head, so only `90b7088` has runs; they cover its four ancestors.

| Phase | Commit | Actions |
|---|---|---|
| VG-01 runtime audit, baseline | `7549b48` | no run of its own; covered by the run on `90b7088` |
| VG-02 paired evaluation, gate | `ac97946` | same |
| Linux digest fix | `95ee0ef` | same |
| VG-03 staging, rollback | `fcbd835` | same |
| VG-04 shadow, drill | `90b7088` | push run [48988176102](https://github.com/PHANI465/visionguard/actions/runs/48988176102), 2026-12-12 14:54Z: **success**. Backend: lint, types, 492 passed and 1 skipped with Postgres and Redis, coverage 96.99 %. Frontend, docs and Docker images also green; real-model job skipped on push. Nightly run [49008825987](https://github.com/PHANI465/visionguard/actions/runs/49008825987), 18:15Z: **success**, real-model job 3 passed, 25 skipped (sample clips are not in git) |

**VG-05 reproduction** (2026-12-12, Windows laptop, fresh clone at `90b7088`): every step gave the expected exit code ([reproduction.log](evidence/VG-05/reproduction.log)). The one-command drill recovered twice ([drill.log](evidence/VG-05/drill.log)). The held-out pairs passed again ([heldout.log](evidence/VG-05/heldout.log)). A field-by-field reconciliation against the VG-01 to VG-04 evidence found 116 matches, 0 mismatches and 6 expected differences ([reconcile.log](evidence/VG-05/reconcile.log)): report hashes, which embed their creation time, and latency, which is re-measured. Release identities, policy, spec and cohort digests, gate decisions, quality values and all four held-out prediction hashes are identical to VG-02. Local checks on the final tree ([checks.log](evidence/VG-05/checks.log)): ruff, format, `mypy backend scripts`, CI's test command (493 passed, coverage 97.19 %), the model-release suite (109 passed) and `mkdocs build --strict`. Linux under WSL2 ([linux.log](evidence/VG-05/linux.log)): 109 passed, with the same fixture digests and exit codes as Windows. Both logs list the earlier failing passes and the test fixes. Details in [handoff/VG-05.md](handoff/VG-05.md). Condensed views: [VG-05-reproduction.png](evidence/VG-05/VG-05-reproduction.png) and [VG-05-verification.png](evidence/VG-05/VG-05-verification.png), both rendered from the logs rather than captured from a window.

## Limits

* All activations were fixture releases in `fixture-staging`. The measured candidates were gated but never activated in `staging`, and they are threshold changes, not new weights.
* Replays only. No live monitor runs inside the API, and a staging replay writes its signal when its session ends. One host, one operator log.
* The shadow predict runs inline, adding about 1 ms per hand to the hands branch.
* Without a reference release, monitoring checks only the error rate: a wrong but error-free release reads as healthy.
* Found in VG-05: the `drill` command writes into its staging directory before the directory's `.gitignore` exists, so its own gate evidence says `90b7088…+dirty` even in a clean clone. Bootstrapping first, as the step-by-step sequence does, avoids it.
* Found in VG-05: this laptop had about 1.5 GB of commit headroom (the page file sits on a full system drive). The drill runs three sessions in one process, and in its third session the object-detector branch hit `MemoryError` (gesture output unaffected, but that session's product stream differs from VG-04's). The same session run in its own process reproduced VG-04's digest. BLAS thread pools were capped (`thread_env` in the reports) to fit.
* Found in VG-05: three tests were sensitive to machine load. Their test-only monitor policy alarmed on a p95 rise of 2 ms in windows of 3 samples, where p95 is the slowest call. A healthy replay read `watch` or `alarm` on this laptop under load and under WSL, and the drill test saw 2.9 ms for 3 ms injected. The test floor is now 20 ms and the drill test injects 40 ms; the pinned `monitor_v1` (5 ms floor, at least 20 samples per window) is unchanged. The lesson carries over to real thresholds: a latency floor must sit above the noise of the window it is measured on. One test also read the caller's BLAS thread variables and is now hermetic.

## Who did what

* **Owner:** chose the gesture path and direct publication to `main`, and authorized each phase. VG-01 to VG-04 reached `main` through the owner's push (Claude's push is denied on this machine). No owner re-run of these results has been recorded yet; rerunning the demo command above is the suggested check.
* **Agent (Claude, Claude Code):** design, code, tests, runs, evidence and docs for VG-01 to VG-05, and this write-up.

Phase records: [handoff/](handoff/) (VG-01 to VG-05), [staging-and-rollback.md](staging-and-rollback.md), [shadow-monitoring.md](shadow-monitoring.md), [evaluation-and-gate.md](evaluation-and-gate.md), [baseline/README.md](baseline/README.md).
