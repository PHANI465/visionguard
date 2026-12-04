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

---
## Lead decisions (2026-12-03, W1 merge)
- **A · make_fused typing**: accepted.
- **B · face boxes**: accepted. `GazeResult.face_boxes` added, and A's estimator now fills it.
- **B · drop counter / browser idle**: accepted. `FrameSource.frames_dropped` and `BrowserFrameSource` (`push_jpeg`, `last_frame_age_s`) are added to `protocols.py`. A's `dropped_frames` was renamed to match.
- **C · session stats on single session**: accepted. `Session` now always carries `duration_s, focus_score, anomaly_count, max_severity`.
- **C · registration flag**: accepted as `GET /api/v1/auth/config → {allow_registration, needs_admin}`.
- **C · user directory**: accepted as `GET /api/v1/users/directory → [{id, username}]` for any role.
