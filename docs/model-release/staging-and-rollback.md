# Staging activation and rollback (VG-03)

Opt-in release control for the server-side gesture model. One **staging environment** is a directory; its state says which release new sessions get. An operator bootstraps a verified baseline, activates a candidate only with passing gate evidence for that environment, and rolls back. Every new staging session binds the active release when its perceptor is built and records what it actually loaded.

Off by default. Without `RELEASE_STAGING_DIR` the server selects gestures exactly as before (`models/hand_gestures.npz` with the default thresholds, else the joint-angle rules), and the runtime never touches a staging directory: the only link is that the sessions router imports `ReleaseNotReadyError` for its `except` clause (an import with no I/O). The browser demo (`frontend/public/models/hand_gestures.web.json`) is separate and unchanged.

## Contracts

### Staging directory

```
<state-dir>/.gitignore        "*": the directory never enters git, wherever it lives
<state-dir>/releases/         this environment's ReleaseStore (VG-02): immutable manifests,
                              content-addressed read-only artifacts
<state-dir>/state.sqlite3     pointer, events, refusals, loads (schema vg-staging-state/1)
```

Use one directory per environment (for example `data/staging/fixture`), on a local disk; SQLite locking is not reliable on network shares. Register releases into `<state-dir>/releases` with `fixture-models --store` or `register --store`, and evaluate with `evaluate --store <state-dir>/releases`.

**Namespace** (fixed when the state is created) is what a gate pass must authorize: `fixture-staging` (fixture-mode evidence; test-only manifests allowed) or `staging` (held-out evidence; test-only manifests refused). These are exactly the values of `authorizes` in the pinned policy `gate_v1.json`.

### State (`backend/model_release/state.py`)

| Table | Content |
|---|---|
| `pointer` (one row) | `generation` (0 when empty, +1 per applied transition), `active_ref` + `active_manifest_sha256`, `previous_ref` + `previous_manifest_sha256`, `last_event_id` |
| `events` (append-only) | one row per **applied** transition: `event_id`, unique `operation_id`, `request_sha256`, `action` (`bootstrap`, `activate`, `rollback`), `generation_before`/`after`, `from_ref`/`from_manifest_sha256`, `to_ref`/`to_manifest_sha256`, `evidence` (JSON), `created_utc` |
| `refusals` | every refused mutation: `operation_id`, `action`, `target_ref`, `expected_generation`, `generation_seen`, `reason`, `created_utc`. A refusal never touches `pointer` or `events` |
| `loads` | one row per new staging session's binding attempt: `generation`, `ref`, `manifest_sha256` (the **selected** release), `artifact_sha256` (the bytes actually **loaded**), `status` (`loaded`/`failed`), `detail`, `session_id`, `observed` (its first prediction: class, confidence, gesture) |

Activation evidence recorded in `events.evidence`: SHA-256 of the evidence file, decision, mode, `authorizes`, report, policy, spec and cohort digests, baseline ref and manifest digest, candidate manifest digest. Rollback evidence: the rolled-back ref and manifest digest. Bootstrap evidence: that it was an explicit selection without gate evidence, and whether the release is test-only.

### Mutation rules

Each mutation is one `BEGIN IMMEDIATE` SQLite transaction (`ReleaseState.transition`):

1. **Operation id.** If an event already has this id: same request (same action, namespace, target, expected generation and evidence-file hash) → return that event, change nothing, exit 0; different request → refused.
2. **Namespace** must match the state's.
3. **Expected generation** must equal the current one (compare-and-set). Bootstrap needs generation 0.
4. **Checks** (below). Artifact checks are the VG-02 store's: registered manifest with the recorded digest, regular file inside the store, size and SHA-256, model validation, a smoke inference on a fixture hand.
5. The pointer update and its event commit together, or neither does.

| Action | Checks before the pointer moves | Pointer after |
|---|---|---|
| `bootstrap` | empty state; the explicit release verifies; test-only only in `fixture-staging` | active = release, previous = none |
| `activate` | something is active; the evidence file is a stored `evaluate` result whose decision **recomputes identically** from its report under the pinned policy; decision `pass`; `authorizes` = this namespace; candidate = `--release`; release not already active; evidence `baseline_manifest_sha256` = active manifest; candidate manifest digest = the evidence's; candidate artifact verifies | active = candidate, previous = old active |
| `rollback` | a previous release exists; its manifest digest is unchanged and its artifact verifies | active = previous, previous = none |

Rollback is one step. Going forward again is a new `activate` with evidence measured against the then-active release. `rollback --signal N` (VG-04) cites an operator signal from the monitoring log: the event's evidence records the signal id, its report digest and reasons, and a retry with the same operation id must cite the same signal. Health reports, signals and the incident drill: [shadow-monitoring.md](shadow-monitoring.md).

### Runtime binding (`backend/model_release/runtime.py`)

```
POST /sessions -> PipelineManager.start -> perceptor_factory(settings)       (unchanged call)
  backend.pipeline.manager.build_perceptor
    RELEASE_STAGING_DIR unset -> DefaultPerceptor(settings)                    (default, unchanged)
    set -> build_staged_perceptor(settings)
             bind_active: read pointer, verify + load the active artifact, record the load
                          any problem -> ReleaseNotReadyError, failed load recorded
             StagedPerceptor(DefaultPerceptor): hands branch factory ->
                          MediaPipeHandBackend(settings, gestures=bound)
SessionRunner.__init__ -> perceptor.bind_tracking(session_id)  -> load.session_id
first frame -> hands branch builds MediaPipeHandBackend (native landmarker loads lazily, as before)
            -> backend.detect -> bound model .predict -> first prediction -> load.observed
```

* **Bound at construction, not at the first frame** (runtime audit F1). The artifact is resolved, verified and loaded before the session's runner starts; the model object stays in memory. A pointer change, or a replaced or deleted file, between construction and the first frame does not change the session's model.
* **Recovery reuses the bound model** (F2). After ten consecutive hand-branch failures the branch rebuilds the backend through the same factory, with the same in-memory model.
* **No silent fallback** (F3). Staging needs `HANDS_ENABLED` and `HAND_GESTURE_MODEL`; a missing state, nothing active, or a missing, corrupt or incompatible active artifact raises `ReleaseNotReadyError`. The API answers `503 release_not_ready` and marks the session row `error`.
* **Thresholds** come from the manifest, so a thresholds-only release is applied as registered.
* **Logs:** `gesture_release_bound` (namespace, generation, ref, manifest and artifact digests, load id), `gesture_release_session` (session id), `gesture_release_observed` (class, confidence, gesture), `gesture_release_load_failed` / `gesture_release_not_ready` (reason).

### Session semantics

| Session | Release it runs |
|---|---|
| Running when an activation or rollback commits | The release it bound at start, until it ends. Nothing reloads it, including branch recovery |
| Started after the commit | The new active release. `status` shows it under `sessions` with its observed prediction |
| Started while the active release cannot be loaded | None: it does not start (`503 release_not_ready`), and a `failed` load is recorded |

To move a running session to the new release, stop it and start a new one.

## Operator sequence

Repository root, PowerShell or bash. Exit codes: 0 applied (or the same operation already applied), 4 refused (nothing changed), 5 not ready (`probe-session`); `evaluate` keeps VG-02's 0/2/3.

```powershell
$S = "data/staging/fixture"
uv run python scripts/model_release.py fixture-models --store $S/releases
uv run python scripts/model_release.py evaluate --mode fixture --store $S/releases `
  --baseline gesture-fixture@baseline-1 --candidate gesture-fixture@candidate-pass-1 --out $S/evidence/pass.json
uv run python scripts/model_release.py bootstrap --state-dir $S --namespace fixture-staging `
  --release gesture-fixture@baseline-1 --operation-id boot-1
uv run python scripts/model_release.py status --state-dir $S                       # generation 1
uv run python scripts/model_release.py activate --state-dir $S --namespace fixture-staging `
  --release gesture-fixture@candidate-pass-1 --evidence $S/evidence/pass.json `
  --expected-generation 1 --operation-id act-1
uv run python scripts/model_release.py probe-session --state-dir $S --video <clip.mp4>   # a NEW session
uv run python scripts/model_release.py rollback --state-dir $S --namespace fixture-staging `
  --expected-generation 2 --operation-id rb-1
uv run python scripts/model_release.py probe-session --state-dir $S --video <clip.mp4>
uv run python scripts/model_release.py status --state-dir $S                       # generation 3
```

* Read `generation` from `status` right before each mutation and pass it as `--expected-generation`. Choose a fresh `--operation-id` per intended change and reuse it only to retry that same change.
* `probe-session` starts one session exactly as the API does (`PipelineManager.start` with the default perceptor factory, real native models) on a video file, writes no session data, and prints the bound release and its first observed prediction. In the API, set `RELEASE_STAGING_DIR=<state-dir>` before starting uvicorn; then every session created through `POST /sessions` is a staging session.
* For real releases use the namespace `staging`, register with `register --store <state-dir>/releases`, and evaluate with `--mode heldout --timing`: only a held-out pass authorizes `staging`.

## Readiness

* `GET /readyz` (staging on) adds `release`: `{"status": "ok"|"error", "namespace", "generation", "active", "hand_landmarker": "ok"|"missing", "detail"}`. It verifies the active artifact without recording a load. `hand_landmarker` keeps the native model's availability separate from the release's: tests substitute the native landmarker, readiness does not.
* **The case that fails readiness explicitly:** the active release's artifact is missing or corrupt (or nothing is active). `/readyz` reports `release.status: error` with the reason, `POST /sessions` returns `503 release_not_ready`, `probe-session` exits 5, and `status` lists the `failed` load. The pointer does not move.

## Recovery

| Situation | What to do |
|---|---|
| A mutation crashed or timed out and you do not know whether it applied | Run the identical command again (same operation id). It prints `unchanged ... already applied` with the event, or applies it now. Never invent a new id for a retry |
| `refused stale generation` | Someone else changed the pointer. Read `status`, decide again, use the new generation and a new operation id |
| Active artifact missing or corrupt (`release_not_ready`) | Restore the identical bytes. A corrupt copy must be deleted first (it is read-only, and the store refuses to overwrite it: `refused: stored artifact … is corrupt`, exit 3). Then `fixture-models --store <state-dir>/releases` regenerates the fixture bytes; for a real release, copy the original file to `<state-dir>/releases/artifacts/sha256/<digest>.npz`. Bytes with another digest never pass the check. Or roll back, if the previous release verifies. Recheck with `/readyz` or `probe-session` |
| Previous artifact missing (`rollback` refused) | Restore its bytes the same way; until then only a new activation with evidence can move the pointer |
| Lock wait | Writers wait up to 10 s (`StateLimits`) for another writer's transaction; readers never block a transaction for long |
| State file damaged | Keep `status --json` exports as the audit copy. Copy `state.sqlite3` only while no command or server is writing. A new environment is `bootstrap` into a new directory; history stays with the old file |

The pointer and its audit row cannot disagree: they commit in one transaction, and `pointer.last_event_id` names the event that set the current pointer.

## Drill results (2026-12-12 UTC)

**Evidence mode: staging drill, fixture-backed.** Disposable state `data/staging/vg03-fixture` (git-ignored), namespace `fixture-staging`, the three VG-02 fixture releases, and `probe-session` on the server's session path with the real native MediaPipe and YOLO models. Probe clip: the MediaPipe test image `victory.jpg` (a hand on a plain wall, image SHA-256 `84cb8853…5764`, not committed) repeated into 10 frames at 5 fps. Full log: [evidence/VG-03/drill.log](evidence/VG-03/drill.log); condensed view: [VG-03-staging.png](evidence/VG-03/VG-03-staging.png) (rendered from the log, not a window capture).

| Step | Pointer after | Release the new session loaded (artifact) | Its first observed prediction | Exit |
|---|---|---|---|---|
| bootstrap `baseline-1` | gen 1, active `baseline-1` | | | 0 |
| activate `candidate-degraded-1` (gate `fail`) | **unchanged** gen 1; refusal recorded | | | 4 |
| session A | gen 1 | `baseline-1` (`8db8e21b…`) | peace 0.9688 | 0 |
| activate `candidate-pass-1` | gen 2, previous `baseline-1` | | | 0 |
| same operation id again | unchanged (`already applied`) | | | 0 |
| new operation, stale generation 1 | unchanged; refusal recorded | | | 4 |
| session B | gen 2 | `candidate-pass-1` (`e3192dc3…`) | peace 0.9866 | 0 |
| rollback | gen 3, active `baseline-1`, previous none | | | 0 |
| session C | gen 3 | `baseline-1` (`8db8e21b…`) | peace 0.9688 | 0 |
| disposable copy with the active artifact zeroed | unchanged gen 3 | none: `failed` load recorded | | 5 |
| delete corrupt copy, `fixture-models` again, new session | unchanged gen 3 | `baseline-1` (`8db8e21b…`) | peace 0.9688 | 0 |

The same clip gives 0.9688 under the baseline and 0.9866 under the candidate (temperature 0.8 sharpens the same decision), so each session's output shows which release it ran, and the session after rollback is back on the baseline's numbers. The fixture releases agree on the label by construction; the drill proves release control, not gesture quality. `status` before and after is in the log. The rule that a session keeps its bound release when the pointer moves under it is shown by `test_the_release_is_bound_at_construction_not_at_the_first_frame` (`tests/test_model_release/test_staging_runtime.py`): `probe-session` runs one session to completion, so it cannot overlap a mutation.

## Limits

* Single host. SQLite on a local disk; no registry service, no cross-host locking.
* `probe-session` binds the release and runs the full local pipeline in one process; the API path is covered by tests (`tests/test_api/test_release_staging.py`) and by the shared `PipelineManager.start` call, not by a live uvicorn run in this phase. VG-06 later ran one live uvicorn session with `RELEASE_STAGING_DIR` set: `/readyz` reported the active release, and the session bound it and recorded its first prediction under the API's session id ([handoff/VG-06.md](handoff/VG-06.md)).
* The staging drill activates the VG-02 **fixture models** (test-only, `fixture-staging`). They separate releases by confidence on the same hand (temperature 1.0 vs 0.8); they say nothing about gesture quality. A real `staging` activation needs a held-out pass, which VG-02 produced for the threshold candidates `gesture-mlp@p3-2026-12-06-t055`/`-t065`.
