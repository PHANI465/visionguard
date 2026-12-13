# Gesture model release workflow

Internal phase records for the server-side gesture model release and rollback project (VG-01 onward). Excluded from the docs site, like `docs/plan/`.

| Read | For |
|---|---|
| [case-study.md](case-study.md) | **Start here.** VG-05: the whole workflow as a short walkthrough (staging shape, data, guardrail, failures that changed decisions, rollback boundary, a tradeoff), the fresh-clone reproduction and demo command, fixture vs measured results, Actions results for VG-01 to VG-06. VG-06 added the drill provenance fix and one live API session |
| [runtime-audit.md](runtime-audit.md) | Where a new session loads the gesture model today (lazily, on the first frame), its failure modes and the release boundary decision |
| [eval-spec-v1.md](eval-spec-v1.md) | Frozen evaluation spec r1: label map, evidence modes, split rules, metrics, proposed gate policy, timing protocol |
| [baseline/README.md](baseline/README.md) | Measured baseline: identities, held-out and fixture results, timing runs, reproduce commands |
| [evaluation-and-gate.md](evaluation-and-gate.md) | VG-02: manifest/report/decision schemas, release store, gate checks and precedence, CLI, measured pass/fail/rejected runs |
| [staging-and-rollback.md](staging-and-rollback.md) | VG-03: opt-in staging state (pointer, events, refusals, loads), activation and rollback rules, binding at perceptor construction, operator sequence, readiness, recovery, drill results |
| [shadow-monitoring.md](shadow-monitoring.md) | VG-04: shadow replay (offline and staging), report schema, monitor policy and threshold interpretation, side-effect boundary, operator runbook, the adverse-case drill |
| [handoff/](handoff/) | One handoff per phase (`VG-NN.md`) |
| [evidence/](evidence/) | Sanitized logs and screenshots per phase |

## Phase-owned paths

The release workflow lives in its own paths. Existing runtime code changes only where a phase handoff says so.

* `backend/model_release/` (package, frozen specs, fixtures)
* `scripts/model_release.py` (CLI)
* `tests/test_model_release/`
* `docs/model-release/`

VG-03 added the opt-in staging hook outside these paths, listed in [handoff/VG-03.md](handoff/VG-03.md#outcome): one setting, an optional gesture model argument in the hand backend, the factory switch in the pipeline manager, a 503 in session start and a readiness block. With `RELEASE_STAGING_DIR` unset, none of it changes behavior. VG-04 changed nothing outside these paths, and VG-05 added documents, evidence and evaluation records under `docs/model-release/`, plus test-only fixes in `tests/test_model_release/`. `test_environment_records_threads_and_blas` no longer depends on the caller's thread variables. The shadow tests' own monitor policy now has a 20 ms latency floor instead of 2 ms, and the drill test injects 40 ms; the pinned `monitor_v1` policy is unchanged. See [case-study.md](case-study.md#limits). VG-06 also stayed inside these paths: the drill writes its staging directory's `.gitignore` before anything else (`state.ignore_in_git`, also used by `ReleaseState.create`), plus one test, documents and evidence.

## Evidence modes

**Fixture**: authored landmarks, CI, control path only. **Held-out**: real HaGRIDv2 test-subject landmarks, paired gesture-only inference. **Staging drill**: deployment control, fixture-backed when labelled. A number is a performance result only in held-out mode.
