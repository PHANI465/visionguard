# Stream D report: platform backend (lead)

**Status:** merged on `main` (`4ffbbdd`, `71bc7cd`). All of `02-CONTRACTS.md` is served, including the three contract additions accepted from stream C.

## What was built
| Area | Files | Notes |
|---|---|---|
| DB | `backend/db/models.py`, `engine.py`, `queries.py`, `migrations/` (+ `alembic.ini`) | Spec tables plus `refresh_tokens`, `uploads`, `app_settings` and `session_summaries` (with activity_seconds, per-level counts, top flags). All spec indexes plus `anomaly_events(session_id, timestamp)`. `alembic check` reports no drift. |
| Auth | `api/security.py`, `routers/auth.py` | bcrypt (rejects passwords over 72 bytes instead of truncating); JWT access + rotating refresh with a stored jti. **Reuse of a rotated refresh token revokes all of the user's tokens.** The first registered user becomes admin (serialized with an advisory lock). Login does a dummy hash for unknown users (no timing oracle). `/auth/config`. |
| API | `routers/*.py`, `schemas.py`, `deps.py`, `errors.py`, `services.py` | `{detail, code}` envelope everywhere (422 keeps FastAPI's array). Redis fixed-window rate limit (global per IP; 10/min on auth endpoints; fails open if Redis is down). Role matrix viewer < monitor < admin. |
| Sessions | `routers/sessions.py` | Start runs `PipelineManager.start` in a worker thread (model load ≈ 3.5 s). Returns 409 at capacity and 422 `source_error`, leaving an `error` row with the message. Stop via PATCH drains the bus so the response already shows `completed` + summary. Sessions whose pipeline is gone are finalized directly. Startup marks orphaned `active` rows as `error`. Live stats on every Session. MJPEG preview draws stream A's overlay server-side. |
| Uploads | `routers/uploads.py` | Streamed to disk in 1 MB chunks with the size limit enforced while streaming; probed with OpenCV; partial files removed on any failure; Range playback (206/416, suffix and open ranges). |
| Events | `events/bus.py`, `subscribers.py`, `webhooks.py`, `snapshots.py` | One loop-side queue. `emit` is thread-safe; **overlays are dropped first** and activity/anomaly/status/session are never dropped. DbWriter batches (0.5 s / 100 rows) and finalizes sessions with a summary. RedisPublisher fans out to `vg:session:{id}` and caches the last status/activity for reconnects. Webhooks: HMAC-SHA256, 3 retries with backoff on 5xx/network errors, an **SSRF guard re-checked at every delivery** (DNS-rebinding safe), min_level, and activity webhooks only on label changes. Snapshots blur faces using the retention setting read at save time. |
| WebSockets | `routers/ws.py` | `/ws/session`: accepts first and then closes with 4401/4403/4404 so browsers see the code; cached replay, ping/pong. `/ws/ingest`: hello/ack, throttle notice above 1.5× target fps, JPEG decode off the event loop, 2 MB frame cap. |
| Workers | `workers/celery_app.py` | Reuses B's Celery app. Nightly retention purge (sessions + cascade + snapshot dirs + stale uploads, never active sessions), summary regeneration, resolver wired for B's `reprocess_file`. |

## Integration fixes made while merging W1 (A+B+C)
* A wrote `dropped_frames` and B read `frames_dropped`, so live status would always have reported 0 drops. Both now use the contract name, and `FrameSource.frames_dropped` + `BrowserFrameSource` are in `protocols.py`.
* `GazeResult.face_boxes` was added, and A's estimator now fills it, so snapshots blur every face rather than only the primary one.
* The frontend `App.test.tsx` failed under load (lazy route chunks vs. the 1 s findBy default). The Testing Library async timeout is now 5 s.
* Dropped the stale `types-redis` stubs (they shadowed redis 8's inline types). Coverage now traces greenlets, so SQLAlchemy-asyncio code is actually measured.
* Email validation accepts internal domains (`.local`, `.internal`), which matters for self-hosted installs. pydantic's `EmailStr` rejected them.

## Tests
* 120 tests in total; D adds 52 (51 integration tests on a real Postgres `visionguard_test` DB built by the Alembic migration, plus unit tests). The integration tests drive **B's real PipelineManager, runner, classifier and scorer** with scripted sources/perceptors, so the whole capture→bus→DB/Redis/webhook path is exercised.
* Coverage: **97% overall** for `backend/`; D packages are 88–100% (workers 100%, bus 100%).
* ruff, ruff format, `mypy --strict` on backend, scripts and tests: all clean. No `type: ignore` added.

## Live end-to-end (real server, real models, 2026-12-03)
`uvicorn backend.main:app`, driven over HTTP + WebSockets like the frontend:

| Scenario | Result |
|---|---|
| `/readyz` | 200: db, redis, pose, face, objects all ok |
| Upload `phone.mp4` (56 s, 720p30) → file session, exam_strict | done in **25.2 s** (2.2× real time), 280 frames; alerts low → medium → **high** (`phone_detected`, `phone_in_hand`); timeline 43 s focused / 10 s phone_use / 3 s focused; focus 82.2 |
| Browser ingest of `second_person.mp4` at real-time 5 fps, 960×540 JPEG | 284 sent, **282 processed**; `second_person` → **high**; every WS message type received (status, overlay, activity, anomaly, session) |
| Analytics summary over both | 2 sessions, 6 anomalies, 2 high, avg focus 79.5 |

## How to run
```powershell
docker compose up -d
uv run alembic upgrade head
uv run uvicorn backend.main:app --port 8000          # API + Swagger at /docs
uv run celery -A backend.workers.celery_app worker --pool=solo
uv run celery -A backend.workers.celery_app beat
uv run pytest                                         # integration tests need the compose Postgres
```

## Known limitations
* One API process owns the pipelines (`PipelineManager` is in-process). Scaling out means sticky routing per session; multiple API workers would each run their own sessions. Documented for stream E's deployment docs.
* Heatmap/trend buckets are UTC. The UI should label them, or a `tz` parameter can be added later.
* Snapshot images need the bearer header (no `?token=`). C2 may request it.
* Rate limiting is per client IP. Behind a proxy it needs the forwarded IP (uvicorn `--proxy-headers`), which stream E's deployment must set.
