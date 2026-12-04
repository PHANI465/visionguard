# Contract change requests

Agents: append entries below (newest last). The lead reviews them at each merge.

Template:
## YYYY-MM-DD · stream X · short title
- **What:** file/type/field
- **Why:**
- **Proposed change:**
- **Workaround in place:**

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
