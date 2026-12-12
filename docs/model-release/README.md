# Gesture model release workflow

Internal phase records for the server-side gesture model release and rollback project (VG-01 onward). Excluded from the docs site, like `docs/plan/`.

| Read | For |
|---|---|
| [runtime-audit.md](runtime-audit.md) | Where a new session loads the gesture model today (lazily, on the first frame), its failure modes and the release boundary decision |
| [eval-spec-v1.md](eval-spec-v1.md) | Frozen evaluation spec r1: label map, evidence modes, split rules, metrics, proposed gate policy, timing protocol |
| [baseline/README.md](baseline/README.md) | Measured baseline: identities, held-out and fixture results, timing runs, reproduce commands |
| [evaluation-and-gate.md](evaluation-and-gate.md) | VG-02: manifest/report/decision schemas, release store, gate checks and precedence, CLI, measured pass/fail/rejected runs |
| [handoff/](handoff/) | One handoff per phase (`VG-NN.md`) |
| [evidence/](evidence/) | Sanitized logs and screenshots per phase |

## Phase-owned paths

The release workflow lives in its own paths. Existing runtime code changes only where a phase handoff says so.

* `backend/model_release/` (package, frozen specs, fixtures)
* `scripts/model_release.py` (CLI)
* `tests/test_model_release/`
* `docs/model-release/`

## Evidence modes

**Fixture**: authored landmarks, CI, control path only. **Held-out**: real HaGRIDv2 test-subject landmarks, paired gesture-only inference. **Staging drill**: deployment control, fixture-backed when labelled. A number is a performance result only in held-out mode.
