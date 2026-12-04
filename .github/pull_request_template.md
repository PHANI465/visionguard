<!--
This checklist is the Definition of Done from docs/plan/01-PLAN.md. The lead runs
these before merging, so filling it in honestly is faster for everyone. Strike out
anything that genuinely does not apply and say why.
-->

## What and why

<!-- One paragraph. What changed, and which brief or issue it comes from. -->

**Stream / brief:**
**Owned paths touched:**

## Definition of done

- [ ] Every path listed in the brief is implemented: no `TODO`, bare `pass`, `NotImplementedError` or placeholder return.
- [ ] `backend/core/**`, `docs/plan/0*.md` and other streams' paths are untouched. Any contract change is a dated entry in `docs/plan/CONTRACT_REQUESTS.md`, not an edit.
- [ ] No weakened checks: no new `# type: ignore`, `noqa` or `eslint-disable` without a one-line justification, and no lowered coverage or thresholds.
- [ ] Thresholds live in named frozen dataclasses or `Settings`, not as inline magic numbers. Pipeline durations use frame timestamps, never wall-clock time.
- [ ] Every public function added has a unit test. Owned packages are at **≥ 85 %** line coverage.
- [ ] Real-model tests are marked `@pytest.mark.models` and pass locally after `uv run python scripts/download_models.py`.
- [ ] `docs/plan/reports/<stream>.md` is written or updated: what was built, files, deps added, deviations, contract requests, test and coverage numbers, how to run, known limits.

## Checks run

```
uv run ruff check . ; uv run ruff format --check . ; uv run mypy backend scripts ; uv run pytest
cd frontend ; npm run lint ; npm run typecheck ; npm test -- --run ; npm run build
```

| Check | Result |
|---|---|
| ruff / format / mypy | |
| `pytest` (+ coverage %) | |
| frontend lint / typecheck / test / build | |
| `mkdocs build --strict` (docs changes) | |

## Deps added

<!-- Python deps and the group/extra they went into; npm deps and dev vs prod. "None" is a fine answer. -->

## Notes for the reviewer

<!-- Deviations from the brief and why, known limitations, anything deliberately left out. -->
