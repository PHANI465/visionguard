# REST API

Base path **`/api/v1`**. JSON in, JSON out, except file uploads (multipart),
snapshots (`image/jpeg`), video playback (byte ranges) and the MJPEG preview.

The authoritative, always-current reference is the OpenAPI schema the running
server generates:

- **Swagger UI** — `/docs` (through nginx: <http://localhost:8080/docs>)
- **Schema** — `/openapi.json`

The frontend's TypeScript types are generated from that schema
(`npm run gen:api`), and `npm run check:api` fails if they have drifted. This page
covers the conventions and the authentication flow, which a schema cannot
explain.

## Conventions

| | |
|---|---|
| Timestamps | ISO-8601 UTC, e.g. `2026-12-03T10:00:00Z` |
| Ids | UUID strings |
| Pagination | `?page=1&page_size=20` (max 100) → `{"items": [...], "total": 137, "page": 1, "page_size": 20}` |
| Errors | `{"detail": "<human message>", "code": "<machine_code>"}` |
| Rate limit | `RATE_LIMIT_PER_MINUTE` per client IP; 10/min on auth endpoints |

Analytics endpoints bucket by UTC, not by the viewer's timezone.

### Error codes

The `code` field is for your code; `detail` is for a human. The dashboard
branches on these:

| Code | Status | Means |
|---|---|---|
| `capacity` | 409 | `MAX_CONCURRENT_SESSIONS` reached. Wait for a session to end and retry. |
| `source_error` | 422 | The video source could not be opened. The session row is created with status `error` and the message. |
| `unknown_profile` | 422 | No such rule profile. |
| `validation_error` | 422 | Request body or query failed validation. FastAPI's own 422s keep their array in `detail`. |
| `payload_too_large` | 413 | Upload exceeded `MAX_UPLOAD_MB`. Enforced while streaming, so a huge file is rejected early. |
| `rate_limited` | 429 | Too many requests. Honour the `Retry-After` header. |
| `conflict` | 409 | E.g. creating a profile that exists, or deleting a built-in. |
| `release_not_ready` | 503 | Only with `RELEASE_STAGING_DIR` set: the staging environment's active gesture release cannot load. The session row is created with status `error` and the reason. |

## Authentication

Short-lived bearer access tokens, long-lived rotating refresh tokens, both JWTs
signed with `JWT_SECRET`.

```mermaid
sequenceDiagram
    autonumber
    participant B as Browser
    participant A as API
    B->>A: GET /api/v1/auth/config (no token)
    A-->>B: {allow_registration, needs_admin}
    note over B: needs_admin is true only while no user exists
    B->>A: POST /api/v1/auth/register {username, email, password}
    A-->>B: 201 User (role=admin, because it is the first user)
    B->>A: POST /api/v1/auth/login {username, password}
    A-->>B: {access_token, refresh_token, token_type, expires_in}
    B->>A: GET /api/v1/sessions (Authorization: Bearer access)
    A-->>B: 200
    note over B,A: ... ACCESS_TOKEN_EXPIRE_MINUTES later ...
    B->>A: GET /api/v1/sessions
    A-->>B: 401
    B->>A: POST /api/v1/auth/refresh {refresh_token}
    A-->>B: new access AND a new refresh token (the old one is now dead)
    B->>A: retry the original request
    A-->>B: 200
```

### Rules that will bite you if you ignore them

- **The first registered user becomes an administrator.** There is no bootstrap
  token. Register immediately after deploying, before anyone else can reach the
  server. `GET /auth/config` reports `needs_admin: true` while no user exists, and
  the login page uses it to show a "create admin" form.
- **After that, registration is closed** unless `ALLOW_PUBLIC_REGISTRATION=true`
  (and then new users get `viewer`). Otherwise administrators create users with
  `POST /users`.
- **Refresh tokens rotate.** Every `POST /auth/refresh` invalidates the token you
  presented. **Reusing a rotated refresh token revokes the entire family** — every
  refresh token that user holds — on the assumption that a replayed token means it
  leaked. Store exactly one, and refresh in a single flight; the dashboard shares
  one refresh call across concurrent 401s for this reason.
- **Passwords** must be at least 10 characters, and bcrypt rejects anything over
  72 bytes rather than silently truncating it.
- **Logging out** (`POST /auth/logout`) revokes the refresh token. The access
  token stays valid until it expires; keep `ACCESS_TOKEN_EXPIRE_MINUTES` short.
- **Rotating `JWT_SECRET` logs everyone out**, immediately and everywhere.

### Roles

`viewer` < `monitor` < `admin`. Each level includes the one before it.

| Role | Can |
|---|---|
| `viewer` | Read everything: sessions, timelines, events, reports, analytics, profiles. |
| `monitor` | Also create and stop sessions, upload videos, write session notes. |
| `admin` | Also delete sessions, edit rule profiles, manage webhooks and users, change retention. An admin cannot delete themselves. |

WebSocket connections authenticate with `?token=<access_token>` in the query
string, because browsers cannot set headers on a WebSocket handshake. See
[WebSockets](websocket.md).

## The endpoint surface

Full signatures and schemas are in `/docs`. The shape of it:

| Group | Endpoints |
|---|---|
| Auth | `POST /auth/register`, `/auth/login`, `/auth/refresh`, `/auth/logout`; `GET /auth/me`, `GET /auth/config` |
| Users | `GET/POST /users`, `PATCH/DELETE /users/{id}` (admin); `GET /users/directory` (any role, for pickers) |
| Sessions | `POST /sessions`, `GET /sessions`, `GET/PATCH/DELETE /sessions/{id}`, `GET /sessions/{id}/timeline`, `/report`, `/preview.mjpg` |
| Uploads | `POST /uploads` (multipart), `GET /uploads/{id}/video` (byte ranges) |
| Events | `GET /sessions/{id}/events`, `GET /events/{id}`, `GET /events/{id}/snapshot` |
| Analytics | `/analytics/summary`, `/activity-breakdown`, `/anomaly-trend`, `/focus-trend`, `/distraction-heatmap`, `/compare` |
| Config | `/config/profiles`, `/config/rules`, `/config/retention`, `/config/signals` |
| Webhooks | `GET/POST /webhooks`, `PATCH/DELETE /webhooks/{id}`, `POST /webhooks/{id}/test` (admin) |
| Health | `GET /healthz`, `GET /readyz` — **outside** `/api/v1` |

## Running a session over the API

```bash
BASE=http://localhost:8080
TOKEN=$(curl -s -X POST $BASE/api/v1/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"admin","password":"your-password"}' | jq -r .access_token)

# 1. Upload a video and use the upload id as the source
UPLOAD=$(curl -s -X POST $BASE/api/v1/uploads \
  -H "Authorization: Bearer $TOKEN" -F file=@clip.mp4 | jq -r .upload_id)

# 2. Start a session. The response carries websocket_url for live events.
curl -s -X POST $BASE/api/v1/sessions \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d "{\"source_type\":\"file\",\"source_id\":\"$UPLOAD\",
       \"rules_profile\":\"exam_strict\",\"target_fps\":5,
       \"metadata\":{\"exam_name\":\"CS301 Midterm\"}}" | jq

# 3. Stop it early (a file session also ends by itself at the end of the video)
curl -s -X PATCH $BASE/api/v1/sessions/$SESSION_ID \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"status":"completed"}' | jq .summary
```

Notes on behaviour that is easy to get wrong:

- `POST /sessions` **starts the pipeline** before responding, including loading
  about 3.5 s of models. It returns 409 `capacity` rather than queueing.
- `PATCH {"status":"completed"}` stops the pipeline and drains the event bus
  before responding, so the response already contains the final summary.
- `GET /sessions/{id}/report` is 404 while a session is active unless you pass
  `?live=true`, which computes a summary on the fly.
- `websocket_url` and `ingest_url` in the response are built from
  `PUBLIC_BASE_URL`. If that is wrong, the dashboard connects to the wrong host —
  see [Deployment](deployment.md#behind-a-reverse-proxy).
- `DELETE /sessions/{id}` removes the rows **and** the session's snapshot
  directory. It is the data-subject deletion path; see
  [Privacy](privacy.md#deleting-a-persons-data).

## Health and readiness

```bash
curl -s http://localhost:8080/healthz   # {"status":"ok"} as long as the process is up
curl -s http://localhost:8080/readyz
```

```json
{
  "status": "ok",
  "db": "ok",
  "redis": "ok",
  "models": { "pose": "ok", "face": "ok", "objects": "ok" }
}
```

`/readyz` returns **503** with `"status": "degraded"` if Postgres or Redis is
unreachable, or if any expected model file is missing. The model check looks for
`pose_landmarker_{POSE_MODEL}.task`, `face_landmarker.task`, and any of the
OpenVINO IR directory, ONNX file or PyTorch weights for `OBJECT_MODEL`. Use
`/healthz` for liveness probes and `/readyz` for readiness and load-balancer
checks — a pod with no weights mounted is alive but useless.

Only when `RELEASE_STAGING_DIR` is set (opt-in staging release control), the body
also carries a `release` object (`status`, `namespace`, `generation`, `active`,
`hand_landmarker`, `detail`). An active gesture release that cannot load, or a
missing `hand_landmarker.task`, makes `/readyz` answer 503 `"degraded"`; a session
whose release cannot load is refused with 503 `release_not_ready`.

![The sessions list](assets/sessions.png){ loading=lazy }
