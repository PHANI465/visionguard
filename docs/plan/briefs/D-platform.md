# Brief D: Platform backend (Claude, lead)

**Branch:** `main` (lead merges own work directly, after tests).
**Goal:** everything in `docs/plan/02-CONTRACTS.md` served by FastAPI, backed by Postgres/Redis, wired to stream B's `PipelineManager`.

## Scope
1. `backend/db/`: SQLAlchemy 2.0 async models for the spec tables plus additions: users.is_active; sessions.notes/error_message; anomaly_events.activity_label/frame_number; webhooks.secret/min_level/failure_count/last_status/last_delivery_at; refresh_tokens (jti, user_id, expires_at, revoked_at); uploads; app_settings (key, JSONB). All indexes from the spec plus anomaly_events(session_id, timestamp). Alembic async env, initial migration.
2. `backend/api/`: routers auth, users, sessions, uploads, events, analytics, config, webhooks; `schemas.py`; `deps.py` (db session, current user, `require_role`); error envelope; pagination helper; Redis rate limiting; CORS; `/healthz`, `/readyz`.
3. Auth: bcrypt hashing, JWT access + rotating refresh (stored jti, revocation on logout/rotation), first-user-admin bootstrap, role matrix from 02-CONTRACTS.
4. `backend/events/`: async `EventBus` implementing `EventSink` (thread-safe `emit` via `loop.call_soon_threadsafe`, bounded queue, overlay-first drop policy); subscribers: `DbWriter` (batched inserts, every 0.5 s / 100 rows), `RedisPublisher` (`vg:session:{id}` channel), `WebhookDispatcher` (HMAC, retries, SSRF guard, min_level filter), session-end hook → summary generation.
5. WebSockets: `/ws/session/{id}` (Redis subscribe → client; initial status/activity replay from Redis cache), `/ws/ingest/{id}` (→ `PipelineManager.browser_source`), MJPEG preview.
6. Reports & analytics SQL (run-length timeline, summaries, breakdowns, trend buckets, heatmap, compare); `SnapshotStore` (face blur, JPEG, path layout `snapshots/{session}/{event}.jpg`).
7. `backend/workers/`: retention purge (nightly Celery beat) and summary regeneration.
8. Infra: Dockerfile.backend, Dockerfile.frontend, docker-compose.prod.yml, GitHub Actions CI (ruff, mypy, pytest with services, frontend lint/test/build), MkDocs site, README.
9. Tests: API integration tests on a real Postgres (service container / local compose) + fakeredis; WS tests with TestClient; webhook signing/retry/SSRF tests.

## Integration (wave 2)
Merge A + B into main, wire `PipelineManager` into app lifespan, run end-to-end on the webcam and the sample videos, fix the seams, then publish the integration report.
