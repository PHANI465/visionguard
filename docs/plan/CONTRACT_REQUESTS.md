# Contract change requests

Agents: append entries below (newest last). The lead reviews them at each merge.

Template:
## YYYY-MM-DD · stream X · short title
- **What:** file/type/field
- **Why:**
- **Proposed change:**
- **Workaround in place:**

## 2026-12-03 · Stream A · Type the vector argument of make_fused

- **What** — `backend/core/testing.py:49` uses bare `np.ndarray`.
- **Why** — With the resolved ML extra, repository-wide strict mypy reports a missing generic type argument.
- **Proposed change** — Annotate the parameter as `vector: np.ndarray[Any, Any] | None = None`. The helper already imports `Any` and converts the input to float32.
- **Workaround in place** — Stream A checks its packages, scripts, and tests directly with strict mypy. All runtime tests can use the existing helper.

## 2026-12-03 · stream B · all detected face boxes for flagged snapshots

- **What** — `backend/core/types.py`, `GazeResult`.
- **Why** — The snapshot store accepts a sequence of face boxes, while gaze currently exposes only the primary box. A frame with two detected faces therefore cannot be blurred reliably through the v1 interface.
- **Proposed change** — Add `face_boxes: list[BBox] = field(default_factory=list)` at the end of `GazeResult`. Have Stream A populate it for every detected face and retain `face_bbox` for the primary overlay.
- **Workaround in place** — Use the available boxes and emit the event without an image if blurring is enabled and their count is below the detected face count.

## 2026-12-03 · stream B · source drop counter and browser idle age

- **What** — `backend/core/protocols.py`, `FrameSource` and the browser ingest interface.
- **Why** — Status messages need a cumulative count of dropped frames. A browser timeout must distinguish a quiet connection from an idle session, including before its first frame.
- **Proposed change** — Specify a read-only `frames_dropped: int` on sources and `last_frame_age_s: float` on a browser-specific protocol alongside `push_jpeg(data, received_ts)`. Define age as seconds since open until the first frame arrives.
- **Workaround in place** — Stream B reads these attributes structurally. The drop count defaults to zero when unavailable. Browser expiry uses the source-reported age from Brief A.

## 2026-12-03 · stream C · Single-session response lacks list summary fields
- **What:** `GET /sessions/{id}` (`Session`) vs `GET /sessions` (`SessionListItem = Session + {duration_s, focus_score, anomaly_count, max_severity}`)
- **Why:** Session Detail needs duration/focus/anomaly stats immediately; the single-session response only carries them inside `summary`, which is absent while a session is active, forcing the UI to derive duration from timestamps and wait for `/report?live=true`.
- **Proposed change:** include the four `SessionListItem` summary fields on the single-session response as well (same names).
- **Workaround in place:** frontend computes duration from `started_at`/`ended_at`, uses `/report?live=true` for live stats, and falls back to the events total for anomaly count.

## 2026-12-03 · stream C · No way to know if registration is open
- **What:** `POST /auth/register` availability (403 unless no users exist or `ALLOW_PUBLIC_REGISTRATION=true`)
- **Why:** the Login page offers a first-run "create admin" flow but cannot tell whether registration is currently allowed without submitting the form and reading a 403.
- **Proposed change:** expose a public bootstrap flag, e.g. `GET /healthz` sibling `GET /api/v1/auth/config → {allow_registration: bool, needs_admin: bool}`.
- **Workaround in place:** the toggle is always shown; a 403/error from register is surfaced as a form alert.

## 2026-12-03 · stream C · Analytics user compare needs a non-admin user directory
- **What:** `GET /analytics/compare?user_ids=` vs admin-only `GET /users`
- **Why:** Analytics compare-by-user needs `{id, username}` options, but viewers/monitors (who may use Analytics) cannot call `/users`, so their user picker is empty.
- **Proposed change:** either allow `GET /users` (id + username only) for any authenticated role, or add `GET /analytics/users → [{id, name}]`.
- **Workaround in place:** the picker is populated from `/users` and degrades to an empty list for non-admins; session compare works for every role.

## 2026-12-04 · stream E · `test_auth_rate_limit` is flaky, so CI will be flaky

- **What:** `tests/test_api/test_auth_users.py::test_auth_rate_limit`, and the fixed window in `backend/api/deps.py::_hit` (`bucket = int(time.time() // window)`).
- **Why:** The test makes 12 auth requests and asserts `codes[-1] == 429` and `codes.count(401) == 8`. The limiter's counter key includes a bucket derived from wall-clock time, so when those 12 requests straddle a minute boundary the counter resets mid-test and the last login returns 401. bcrypt makes the sequence take several seconds, so the window boundary falls inside it often: the suite failed on 1 of 3 full runs here and passes every time with `-p no:randomly` or when the file is run alone. It is a timing race, not an ordering bug — randomised ordering just changes when in the minute the test starts.
- **Proposed change:** either pin the bucket in the test (monkeypatch `time.time`, or freeze it for the duration of the request burst), or make `_hit` use a sliding window anchored at the first hit (`SET key 1 EX window NX` then `INCR`), which also removes the user-visible artefact that a client can get 2× the limit across a boundary.
- **Workaround in place:** none available to me — `tests/**` and `backend/**` are outside my paths, and pinning a seed or adding `-p no:randomly` in CI would hide the race rather than fix it. `.github/workflows/ci.yml` therefore runs the suite as the brief specifies and will fail intermittently until this is fixed.

---
## Lead decisions (2026-12-03, W1 merge)
- **A · make_fused typing**: accepted.
- **B · face boxes**: accepted. `GazeResult.face_boxes` added, and A's estimator now fills it.
- **B · drop counter / browser idle**: accepted. `FrameSource.frames_dropped` and `BrowserFrameSource` (`push_jpeg`, `last_frame_age_s`) are added to `protocols.py`. A's `dropped_frames` was renamed to match.
- **C · session stats on single session**: accepted. `Session` now always carries `duration_s, focus_score, anomaly_count, max_severity`.
- **C · registration flag**: accepted as `GET /api/v1/auth/config → {allow_registration, needs_admin}`.
- **C · user directory**: accepted as `GET /api/v1/users/directory → [{id, username}]` for any role.

## Lead decisions (2026-12-04, E merge)
- **E · flaky `test_auth_rate_limit`**: accepted as the sliding-window option. `_hit` now anchors the window at the first hit (`SET NX EX`, then `INCR`, in one MULTI), and `Retry-After` comes from the key's TTL. Regression test `test_rate_limit_window_does_not_reset_at_minute_boundary` fails on the old code. CI needs no workaround.
- **E · lead fix at merge**: `docker-compose.prod.yml` now sets `name: visionguard-prod`. Without it, running the prod stack from a dev checkout joined the dev project (`ycic`), reused its `pgdata` volume, and `down -v` would have deleted the dev database.


## 2026-12-04 · stream B3 · Primary ROI and handheld evidence ownership

- **What** — The object detector's region/hold result needs the ROI or source track for each handheld score.
- **Why** — It currently scores the largest YOLO box and combines class-level scores across frames. The enrolled subject can be smaller than a bystander, and a held score can outlive its original detection.
- **Proposed change** — Let the perceptor supply the previous primary subject's ROI to the regional stage. Return that ROI and per-class evidence ownership with each result, and scope hold state to that owner.
- **Workaround in place** — B3 gates regional phone/book scores when the largest box changes owners or belongs to a bystander. Raw YOLO boxes are assigned individually, with hand landmarks to resolve overlaps.

## 2026-12-12 · VG-03 (model release) · Opt-in staging release control in the API

- **What** — `POST /api/v1/sessions` can answer `503 {"code": "release_not_ready"}`, and `GET /readyz` gains an optional `release` object (`status`, `namespace`, `generation`, `active`, `hand_landmarker`, `detail`). `Settings.release_staging_dir` (`RELEASE_STAGING_DIR`) is new.
- **Why** — With staging release control on, a new session binds the staging environment's active gesture release when its perceptor is built. If no verified release can be bound, the session must fail explicitly instead of silently running another model (runtime audit F3).
- **Proposed change** — Document both in 02-CONTRACTS as opt-in staging behavior. With the setting unset (the default) neither the code nor the `/readyz` body appears, so no existing client sees a difference.
- **Workaround in place** — None needed; shipped opt-in in VG-03 (`docs/model-release/staging-and-rollback.md`). 02-CONTRACTS is not edited inside the phase boundary.
