# Contributing

Thanks for looking. This page covers what has to pass before a change lands, the
conventions the codebase holds to, and recipes for the changes people most often
want to make.

If you have not run the project yet, start with
[Getting started](https://github.com/PHANI465/visionguard/blob/main/docs/getting-started.md).

## Checks

Everything below runs in CI, and CI is the same set of commands. Run them before
you open a pull request.

**Backend** (from the repository root):

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy backend
uv run pytest
```

**Frontend** (from `frontend/`):

```powershell
npm run lint
npm run typecheck
npm test -- --run
npm run build
```

**Docs**, if you touched `docs/` or `mkdocs.yml`:

```powershell
uv sync --group docs
uv run mkdocs build --strict
```

### The slower suites

`uv run pytest` skips tests that need hardware, the network or real model
weights. Run them deliberately:

| Command | Needs |
|---|---|
| `uv run pytest -m integration` | The compose Postgres on `localhost:55432` |
| `uv run pytest -m models` | `scripts/download_models.py` to have run |
| `uv run pytest -m camera` | A real webcam, and your permission to use it |

The `models` suite is the one worth running if you change anything in
`backend/perception/`, `backend/objects/` or `backend/pose/` — the fast tests use
synthetic frames and will not catch a real-model regression. CI runs it nightly
and on manual dispatch, not on every push, because it downloads several hundred
megabytes.

Scenario tests that need labelled sample clips skip unless the clips are present;
they are not in git (`data/sample_videos/` is ignored).

### Coverage

The backend gate is 85 % (`--cov-fail-under=85`). Do not lower it. If a change
cannot be covered, say why in the pull request rather than adjusting the
threshold.

## Conventions

These are not style preferences; several of them are correctness rules that have
caused bugs when broken.

- **Pipeline durations use frame timestamps, never wall-clock time.** A session
  replaying a file at 10× must produce the same results as a live one. Anything
  that measures "for how long" takes the time from the `Frame`, not from
  `time.monotonic()`.
- **Coordinates are normalised 0..1, angles are degrees, pipeline timestamps are
  epoch seconds, API timestamps are ISO-8601 UTC.** The docstring at the top of
  `backend/core/types.py` is the contract.
- **Thresholds live in named frozen dataclasses or in `Settings`.** No inline
  magic numbers. A reviewer should be able to find every tunable constant by its
  name, and every one should say what it means.
- **Type hints everywhere; mypy runs strict.** No `# type: ignore` or `# noqa`
  without a one-line comment saying why it is unavoidable.
- **`structlog`, not `print`.** `print` is for `scripts/` only.
- **No stubs.** No `TODO`, no `pass`-only bodies, no `NotImplementedError`, no
  tests skipped to make a suite green. If something cannot be finished, leave it
  out and say so.

## Commits and branches

Small, conventional commits:

```
feat(anomaly): hysteresis on severity band transitions
fix(objects): clamp region crops to frame bounds
test(pose): landmark smoothing under dropped frames
docs(deployment): document the models volume
chore(ci): cache the model download
```

Scope is the package or area (`pose`, `gaze`, `objects`, `activity`, `anomaly`,
`api`, `ws`, `frontend`, `ci`, `docs`). One logical change per commit; a
refactor and a behaviour change belong in separate commits.

Work on a branch and open a pull request. The
[template](https://github.com/PHANI465/visionguard/blob/main/.github/pull_request_template.md)
is the definition of done — if a box
does not apply, say so rather than leaving it blank.

## Project layout

```
backend/
  core/          types, features, events, rules, protocols — the contracts
  capture/       frame sources: webcam, file, RTSP, browser ingest
  pose/ gaze/    MediaPipe landmark extraction and derived features
  objects/       YOLO detection, CLIP region stage, lens proposals
  perception/    parallel branch execution and fusion into Signals
  activity/      window classification (heuristic, GRU gate)
  anomaly/       rule evaluation, statistical baseline, scoring
  pipeline/      per-session runner, manager, worker threads
  events/        event bus, Redis fan-out, HMAC webhooks
  api/           FastAPI routers, schemas, services, auth
  db/            SQLAlchemy models, migrations live in alembic/
  workers/       Celery: retention purge, summaries, file replay
frontend/src/    React dashboard
data/rules/      the five built-in rule profiles, as JSON
docs/            this documentation site
scripts/         model download, export, fine-tuning, evaluation
```

`backend/core/` is the contract layer: types, the feature schema, event shapes,
the rule engine and the protocols that let implementations be swapped. Changing
it changes everything downstream, so changes there need a reason that cannot be
served by adding to a leaf package.

## Recipes

### Add a rule to a profile

No code. Edit the profile JSON in `data/rules/`, or use the dashboard's rule
editor, which writes the same structure to the database.

```json
{
  "id": "second_screen_visible",
  "description": "second screen visible",
  "signal": "second_screen_visible",
  "op": "==",
  "value": true,
  "min_duration_s": 3.0,
  "severity": 0.7,
  "cooldown_s": 10,
  "enabled": true
}
```

Set `min_duration_s` before you reach for a lower severity: it removes flicker
without hiding real events.
[Rule profiles](https://github.com/PHANI465/visionguard/blob/main/docs/rules.md)
documents every field
and lists the signals you can reference.

### Add a signal

A signal is a named, documented field on the `Signals` dataclass in
`backend/core/features.py`. Adding one touches four places:

1. The field on `Signals`, with a comment saying what it means and its units.
2. Whatever computes it — usually `backend/perception/fusion.py`.
3. A description in `SIGNAL_DOCS` in `docs/hooks.py`. The docs build fails
   without it, on purpose: an undocumented signal in the rule editor is a signal
   nobody can use.
4. A test that drives it from realistic inputs, not just from a constructed
   `Signals` instance.

If the signal should also enter the model's feature vector, that is a change to
the 114-float schema in `backend/core/features.py` and a version bump — it
invalidates any trained classifier. Treat it as a bigger change.

### Add a setting

Add the field to `Settings` in `backend/config.py`, under the right `# ---`
section comment, with a default that is safe for someone who does not know it
exists. Then describe it in `SETTING_DOCS` in `docs/hooks.py`; `mkdocs build
--strict` fails until you do, which keeps the deployment documentation honest.

Settings that an operator should be able to change without a restart belong in
`app_settings` and a `/config` endpoint instead — see how retention does it.

### Change the API or WebSocket contract

`docs/plan/02-CONTRACTS.md` is the source of truth that the frontend and backend
were built against. A change there is a coordinated change: update the contract,
the Pydantic schemas, the TypeScript types, and the documentation pages under
`docs/`, in one pull request.

## Documentation

The signal, activity-label, profile, setting and feature-schema tables in the
docs are **generated** by `docs/hooks.py` from the code at build time, and
inserted where a page contains a marker like:

```markdown
<!-- generated: signals -->
```

Do not hand-edit a generated table; edit the description dictionaries in
`docs/hooks.py`. The generator warns about any field it does not have a
description for, and `--strict` turns warnings into failures — which is how the
documentation is kept from drifting away from the code.

Prose pages are plain Markdown under `docs/`, with Material for MkDocs
extensions available (admonitions, tabs, Mermaid diagrams). `uv run mkdocs serve`
gives you live reload.

## Licence of contributions

VisionGuard is AGPL-3.0 — see
[LICENSE](https://github.com/PHANI465/visionguard/blob/main/LICENSE) and the
explanation of why that licence and not a permissive one. By contributing you
agree your contribution is licensed under the same terms.
