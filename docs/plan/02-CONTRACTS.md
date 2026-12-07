# API + WebSocket contract (v1)

OWNED BY THE LEAD. Stream D implements it, and stream C builds against it (MSW mocks until the backend is live, then types generated from `/openapi.json`). Python-side models: `backend/core/events.py` (WS/webhooks) and `backend/core/rules.py` (profiles).

## Conventions

* Base path `/api/v1`. JSON only (except uploads, snapshots, MJPEG). Timestamps are ISO-8601 UTC (`2026-12-03T10:00:00Z`). IDs are UUID strings.
* Auth: `Authorization: Bearer <access_token>`. WebSockets use the `?token=<access_token>` query param.
* Roles: `viewer` (read everything) < `monitor` (+ create/stop sessions, notes, upload) < `admin` (+ delete, rules, webhooks, users, retention).
* Errors: `{"detail": "<human message>", "code": "<machine_code>"}` with the proper status (400/401/403/404/409/413/422/429). 422 keeps FastAPI's validation array in `detail`.
* Pagination: `?page=1&page_size=20` (max 100) → `{"items": [...], "total": 137, "page": 1, "page_size": 20}`.

## Auth

| Method | Path | Body | Response |
|---|---|---|---|
| POST | `/auth/register` | `{username, email, password}` (password ≥ 10 chars) | 201 `User`. Allowed when no users exist (that user becomes **admin**) or when `ALLOW_PUBLIC_REGISTRATION=true` (role viewer); else 403 |
| POST | `/auth/login` | `{username, password}` (username or email) | `{access_token, refresh_token, token_type:"bearer", expires_in}` |
| POST | `/auth/refresh` | `{refresh_token}` | same as login (refresh token rotated) |
| POST | `/auth/logout` | `{refresh_token}` | 204 (refresh token revoked) |
| GET | `/auth/me` | — | `User` |
| GET | `/auth/config` | — (public, no token) | `{allow_registration: bool, needs_admin: bool}`. `needs_admin` is true while no users exist (first-run admin bootstrap). *(added 2026-12-03, C request)* |

`User = {id, username, email, role: "admin"|"monitor"|"viewer", is_active, created_at}`

## Users (admin)

`GET /users` (paginated) · `GET /users/directory` → `[{id, username}]` for **any authenticated role** (pickers, e.g. Analytics compare; added 2026-12-03, C request) · `POST /users {username,email,password,role}` → 201 `User` · `PATCH /users/{id} {role?, is_active?, password?}` · `DELETE /users/{id}` → 204 (an admin can't delete themself)

## Sessions

```jsonc
// Session
{
  "id": "uuid", "user_id": "uuid",
  "source_type": "webcam" | "rtsp" | "file" | "browser",
  "source_id": "0",                    // device index, URL, upload id, or "browser"
  "rules_profile": "exam_strict",
  "target_fps": 5,
  "status": "active" | "completed" | "error",
  "started_at": "...", "ended_at": null,
  "total_frames": 0,
  "notes": null,
  "error_message": null,
  "metadata": {"exam_name": "CS301 Midterm", "student_id": "stu_12345"},
  "websocket_url": "ws://host/ws/session/{id}",
  "ingest_url": "ws://host/ws/ingest/{id}" ,   // only for source_type=browser
  "duration_s": 0.0,                    // live: now - started_at while active
  "focus_score": null,                  // 0–100, live-computed while active; null before any activity
  "anomaly_count": 0,
  "max_severity": 0.0,
  "live": SessionLive | null,           // W3: only while the pipeline runs in this API process
  "summary": SessionSummary | null       // present once completed
}
// SessionLive (W3, proctor ranking without opening one WS per tile)
{"state": "starting"|"calibrating"|"running"|"reconnecting"|"stopped"|"error",
 "level": "none"|"low"|"medium"|"high", "severity": 0.0,   // last anomaly result; 0..1
 "activity": "focused_work" | null, "people": 1, "fps": 4.9}
```

| Method | Path | Notes |
|---|---|---|
| POST | `/sessions` | body `{source_type, source_id, rules_profile, target_fps (1–30), metadata}` → 201 `Session`; starts the pipeline. 409 if `max_concurrent_sessions` reached. 422 if the profile doesn't exist |
| GET | `/sessions` | filters: `status`, `from`, `to`, `q` (searches metadata values), `min_anomalies`, `user_id`, `sort` (`-started_at` default, `started_at`, `-focus_score`, `-anomaly_count`) → paginated `Session` (the four stats fields are on every `Session`; `SessionListItem` = `Session`, added 2026-12-03, C request) |
| GET | `/sessions/{id}` | `Session` |
| PATCH | `/sessions/{id}` | `{status?: "completed" (= stop), notes?, metadata?}` |
| DELETE | `/sessions/{id}` | 204; deletes rows + snapshots (admin) |
| GET | `/sessions/{id}/timeline` | `{session_id, started_at, ended_at, segments:[{start, end, label, confidence}], anomalies:[{id, timestamp, severity, level, flags}]}`. Segments are run-length merged from activity_logs |
| GET | `/sessions/{id}/report` | `SessionSummary` (404 while active, unless `?live=true`, which computes on the fly) |
| GET | `/sessions/{id}/preview.mjpg?token=&fps=` | MJPEG stream with an overlay drawn server-side (webcam/rtsp/file sources only). W3: optional `fps` (0.5–30, else 422) lowers the rate for grid tiles; capped at the session's `target_fps` |
| GET | `/sessions/{id}/recording.mp4?token=` | W4 P2: the finished recording of a session created with `record: true` (Range requests supported, so `<video>` can seek). 404 `no_recording` while active or when nothing was recorded |
| GET | `/sessions/{id}/profile` | W3: the `RuleProfile` exactly as the session ran with it (snapshot taken at create). 404 `no_snapshot` for older sessions |
| GET | `/sessions/{id}/people` | W3: `PeopleOut` (below). Empty lists when tracking was off |
| GET | `/sessions/{id}/phone-episodes` | W3: filter `person_id` (≥1) → paginated `PhoneEpisodeOut`, ordered by `started_at` |

`SessionSummary = {session_id, total_duration_s, activity_breakdown: {label: fraction}, activity_seconds: {label: seconds}, anomaly_count, anomaly_count_by_level: {low, medium, high}, max_severity, avg_severity, focus_score (0–100), top_flags:[{flag, count}], people_count, phone_seconds, phone_episode_count, generated_at}` (the three people fields are W3; 0 when tracking was off)

### People and phone episodes (W3)

```jsonc
// PeopleOut
{"session_id": "uuid",
 "people": [{"person_id": 1, "label": "P1", "seat": 1, "is_primary": true,
             "first_seen": "...", "last_seen": "...",          // last_seen = session end (or now) if still visible
             "present_s": 80.0, "away_s": 10.0, "absent_s": 10.0, "departures": 1,
             "phone_s": 40.0, "phone_episodes": 2}],
 "intervals": [{"person_id": 1, "state": "present"|"away"|"absent", "start": "...", "end": "..."}]}
// PhoneEpisodeOut
{"id": "uuid", "session_id": "uuid", "person_id": 1, "started_at": "...", "ended_at": null,
 "duration_s": 10.0, "interaction": "calling"|"texting"|"browsing"|"holding",
 "interaction_seconds": {"texting": 8.0, "holding": 2.0}}
```

* `person_id` is session-scoped (1, 2, …), never a real-world identity. Appearance embeddings stay in memory; no face recognition.
* Presence is the run-length of each `person` event's `state` (the state *after* the event). A person's last interval closes at the session end (or now while active). Time before a person's first event isn't attributed to them. Intervals are sorted by `(start, person_id)`.
* `present` = visible and in their seat (head turns don't change it); `away` = visible but outside their seat (standing, walking, leaning in without a seat); `absent` = not visible.
* Phone time: ended episodes count `duration_s`; an open episode runs to the session end (or now).

focus_score = 100 × seconds(focused_work + reading + writing) / seconds(all labels except absent). It is 0 if the subject was absent the whole time.

### Live label feedback (added 2026-12-06)

Human verdicts on live predictions, from the Monitor feedback panel. Used to grade live tests and as corrected ground truth.

```
PUT    /sessions/{id}/feedback              (monitor) FeedbackIn → FeedbackOut; upsert by item_key
DELETE /sessions/{id}/feedback/{item_key}   (monitor) 204 | 404
GET    /sessions/{id}/feedback              (any)     FeedbackSummaryOut
```

```jsonc
// FeedbackIn
{"item_key": "activity:120",          // [A-Za-z0-9_:.-]{1,80}; unique per session
 "kind": "activity"|"anomaly"|"person"|"phone_episode",
 "predicted": "phone_use",            // activity label, sorted comma-joined anomaly flags, "<event>:<state>", interaction
 "verdict": "correct"|"wrong",
 "corrected_label": "reading"|null,   // activity + wrong only; must differ from predicted
 "start_at": "...", "end_at": null,   // end_at null while the segment is open; the UI re-sends on close
 "frame_number": 120}
// FeedbackSummaryOut
{"session_id": "uuid", "total": 5, "correct": 2, "wrong": 3, "accuracy": 0.4,   // accuracy null when total = 0
 "by_prediction": [{"kind": "activity", "predicted": "focused_work", "correct": 0, "wrong": 2, "accuracy": 0.0}],
 "confusion": [{"predicted": "focused_work", "actual": "reading", "count": 2}],  // count desc
 "items": [FeedbackOut]}                                                          // by start_at, item_key
```

Item keys the dashboard uses: `activity:<frame of the segment's first message>`, `anomaly:<event_id>`, `person:<person_id>:<frame>:<event>`, `phone:<episode_id>`. Rows are deleted with their session (FK cascade, so retention covers them).

## Uploads

`POST /uploads` multipart `file` (video/*, ≤ MAX_UPLOAD_MB) → 201 `{upload_id, filename, size_bytes, duration_s, fps, width, height}`. Use `upload_id` as `source_id` with `source_type:"file"`.
`GET /uploads/{upload_id}/video?token=` streams the original file with HTTP Range support (Session Detail video scrubber; the overlay is not stored, so snapshots + timeline are what show the ML view for past moments).

## Events

`AnomalyEventOut = {id, session_id, timestamp, severity, level, flags, rule_score, deviation_score, activity_label, frame_number, snapshot_url | null, metadata}`

| Method | Path | Notes |
|---|---|---|
| GET | `/sessions/{id}/events` | filters `level` (repeatable), `flag`, `from`, `to`, `sort` (`timestamp`, `-severity`) → paginated `AnomalyEventOut` |
| GET | `/events/{event_id}` | `AnomalyEventOut` |
| GET | `/events/{event_id}/snapshot` | `image/jpeg` (404 if none saved) |

## Analytics (all accept `from`, `to`, `user_id`, `session_ids` (comma-separated), `rules_profile`)

| Path | Response |
|---|---|
| `/analytics/summary` | `{sessions, total_duration_s, avg_focus_score, anomaly_count, high_severity_count, most_common_activity}` |
| `/analytics/activity-breakdown` | `{seconds: {label: s}, fractions: {label: f}}` |
| `/analytics/anomaly-trend?granularity=day\|hour` | `{buckets: [{bucket_start, low, medium, high}]}` |
| `/analytics/focus-trend?granularity=day\|week` | `{points: [{bucket_start, avg_focus_score, sessions}]}` |
| `/analytics/distraction-heatmap` | `{cells: [{weekday: 0-6 (Mon=0), hour: 0-23, count}]}`. Counts transitions *into* phone_use/looking_away/idle/absent plus anomaly events |
| `/analytics/compare?session_ids=a,b` or `?user_ids=a,b` | `{items: [{id, name, focus_score, activity_breakdown, anomaly_count, max_severity, total_duration_s}]}` |

## Config

| Method | Path | Notes |
|---|---|---|
| GET | `/config/profiles` | `[{name, description, is_builtin, rule_count}]` |
| POST | `/config/profiles` | body `RuleProfile` → 201 (admin) |
| GET | `/config/rules?profile=name` | `RuleProfile` (see below) |
| PUT | `/config/rules?profile=name` | body `RuleProfile` → updated (admin). Built-ins are editable and resettable |
| POST | `/config/profiles/{name}/reset` | restore a built-in from `data/rules/{name}.json` |
| DELETE | `/config/profiles/{name}` | custom profiles only |
| GET/PUT | `/config/retention` | `{retention_days (1–3650), save_flagged_frames, blur_faces}`; GET adds `last_purge_at` (ISO or null) and `last_purged_sessions` (int or null) |
| POST | `/config/retention/purge?dry_run=true` | admin. `PurgeReport {dry_run, ran_at, cutoff, sessions, uploads, snapshot_bytes, recording_bytes, upload_bytes}`; `dry_run` defaults to true (report only), false deletes |
| GET | `/config/signals` | `{signals: [{name, type: "bool"\|"number"\|"string"}], activity_labels: [...]}`, used by the rule editor |

```jsonc
// RuleProfile
{
  "name": "exam_strict", "description": "...",
  "rules": [{"id": "phone_detected", "description": "Phone visible", "signal": "phone_visible",
             "op": "==", "value": true, "min_duration_s": 0.5, "severity": 0.8, "cooldown_s": 10, "enabled": true}],
  "thresholds": {"low": 0.3, "medium": 0.6, "high": 0.8},
  "baseline_enabled": true, "baseline_window_s": 60, "ema_alpha": 0.4,
  "alerts_enabled": true, "severity_enabled": true, "event_cooldown_s": 10
}
```

## Webhooks (admin)

`POST /webhooks {url, event_types: ["anomaly"|"activity"|"session"|"person"|"phone_episode"], min_level?: "low"|"medium"|"high"}` → 201 `{id, url, event_types, min_level, is_active, created_at, secret}` (**secret shown only once**) · `GET /webhooks` · `PATCH /webhooks/{id} {is_active?, event_types?, min_level?}` · `DELETE /webhooks/{id}` · `POST /webhooks/{id}/test` → `{delivered: bool, status_code, latency_ms, error}`

Delivery: `POST url` with the JSON body = the event (same as WS) + `{"delivery_id"}`. Headers: `X-VisionGuard-Event: anomaly`, `X-VisionGuard-Signature: sha256=<hex HMAC of raw body with secret>`, `X-VisionGuard-Timestamp`. `min_level` only filters `anomaly`; `activity` is delivered on label changes only; `person` and `phone_episode` are change-only already and always delivered. Retries 3× with exponential backoff on 5xx/timeouts. Private/loopback targets are rejected unless `WEBHOOK_ALLOW_PRIVATE_TARGETS=true`.

## Health

`GET /healthz` → `{status:"ok"}` · `GET /readyz` → `{status, db, redis, models: {pose, face, objects}}` (both outside `/api/v1`)

## WebSocket: live events `WS /ws/session/{id}?token=`

Server → client JSON messages (exact models: `backend/core/events.py`). Every message has `type`, `session_id`, `timestamp`.

```jsonc
{"type":"activity","label":"focused_work","confidence":0.91,"changed":false,"probabilities":{"focused_work":0.91,"...":0.0},"model":"heuristic-v1","frame_number":125}
{"type":"anomaly","event_id":"uuid","severity":0.82,"level":"high","flags":["phone_detected"],"new_flags":["phone_detected"],"rule_score":0.8,"deviation_score":0.2,"activity_label":"phone_use","frame_number":130,"snapshot_url":"/api/v1/events/uuid/snapshot"}
{"type":"overlay","sequence":130,"width":960,"height":540,
 "persons":[{"track_id":1,"keypoints":[[0.51,0.32,0.99], "... 33 total"],"bbox":[0.3,0.1,0.7,0.95]}],
 "face":{"bbox":[0.45,0.15,0.58,0.35],"yaw":-12.5,"pitch":3.1,"roll":1.0,"gaze_region":4,"off_screen":false,"eyes_closed":false},
 "objects":[{"label":"phone","confidence":0.77,"bbox":[0.6,0.5,0.7,0.65],"track_id":3}],
 "severity":0.41,"level":"low"}
{"type":"status","state":"calibrating","fps":4.9,"latency_ms_p50":61.0,"latency_ms_p95":118.0,"baseline_progress":0.45,"frames_processed":140,"frames_dropped":0,"message":null}
{"type":"session","event":"started"|"ended","status":"active"|"completed"|"error","total_frames":0,"message":null}
// W3, only when PEOPLE_TRACKING_ENABLED (default on)
{"type":"person","person_id":2,"event":"appeared"|"state_changed"|"left"|"returned"|"seat_changed"|"subject_mismatch",
 "state":"present"|"away"|"absent","seat":1,"previous_seat":null,"absent_s":null,"is_primary":false,"frame_number":410}
{"type":"phone_episode","episode_id":"uuid","person_id":1,"event":"started"|"ended","started_at":"...","ended_at":null,
 "duration_s":0.0,"interaction":"holding","interaction_seconds":{"holding":0.0},"frame_number":420}
```

* `person`: `state` is the presence after the event. `appeared` = first sighting of a new id; `state_changed` = present ↔ away while visible; `left` (state absent) / `returned` (`absent_s` = time gone); `seat_changed` (`previous_seat` null on first assignment); `subject_mismatch` = someone other than the enrolled subject holds the primary seat (`person_id` is the occupant). No `left` is emitted for people still visible when the session stops.
* `phone_episode`: sent on start and end of one person's continuous phone use; `ended` carries the same `episode_id`, the final `duration_s` (frame timestamps) and per-type `interaction_seconds`. Stored by upsert on `episode_id`.
* Overlay `persons[]` gain optional `person_id`, `seat`, `state`, `phone` (null when tracking is off). New rule signals: `subject_mismatch` (bool), `phone_interaction` (string: `none`/`calling`/`texting`/`browsing`/`holding`).
* W4 (2026-12-06): overlay `persons[]` gain optional `posture` (`upright`/`slouching`/`turning`/`standing`/`unknown`; `standing` for anyone the tracker sees standing, the pose posture for the primary, else null). `Posture` gains `standing`; `TrackedPerson` gains `standing`. New rule signals: `presence` (string: `present`/`away`/`absent`, the enrolled subject's seat state) and `down_glances` (int: ≥ 2 s head-down looks without writing motion in the last 60 s). `person_count` counts bodies (poses with both shoulders, plus plausible extra person boxes) and `face_count` is capped by it. Deviation scoring is muted while the subject is `away` or `standing`. The activity model name is `heuristic-v3`; the deployed classifier adds a 2.5 s minimum dwell before a label switch.
* W4 P3 (2026-12-06): hands. Overlay events gain optional `hands[]`: `{landmarks: 21 × [x, y] normalized, side, gesture, primary}`. `gesture` is a `HandGesture` value (`open_palm`/`fist`/`point`/`peace`/`thumb`/`middle_finger`/`pinch`/`other`); `primary` marks the primary subject's hands. `FusedFeatures.hands` lists every `HandObservation`. New rule signals: `hands_visible` (int 0..2), `hand_gesture` (string: the primary's most telling gesture, or `none`), `rude_gesture` (bool), `hand_activity` (string `HandActivity`: `none`/`still`/`writing`/`scrolling`/`moving`), `hands_hidden_down` (bool: head down with no hand in view, once hands were seen this session) and `ear_grip` (bool: a curled hand reaching the ear). The feature vector is unchanged (schema v1). New exam_strict rules: `phone_hidden_at_ear`, `thumb_scrolling`, `hands_hidden_down`, `rude_gesture`; security_strict gains `rude_gesture`. Settings: `hands_enabled`, `hand_max_hands`.
* W4 framing gate (2026-12-06): `PipelineState` gains `framing` (live sources: monitoring waits for the start check, or is paused because the camera moved); `StatusEvent.message` carries the guidance then, and advisory tips while running. New rule signal `camera_moved` (bool, true while paused by a camera move; the paused frames reach the rules with only this signal set and never train the baseline). exam_strict and security_strict gain `camera_moved` (medium). Setting: `framing_gate_enabled`.
* Camera setup + one framing range (2026-12-06): `StatusEvent.framing: FramingStatus | null` (live sources with the gate): `phase` (`checking` setup / `ok` / `readjust` / `moved`), `checks` (`face`, `position`, `distance`, `shoulders` required; `hands` advisory), `hold_progress` 0..1 (setup), `zone` (x1, y1, x2, y2: where the face centre must stay) and `face_height` (min, max share of the frame height). Setup no longer starts monitoring on a timeout. While monitoring, 3 s out of the range with the face in view sets the new rule signal `framing_off` (bool; asked to readjust, monitoring continues). exam_strict and security_strict gain `framing_readjust` (low).
* W4 P3 gesture model (2026-12-06): `HandObservation.gesture` comes from the HaGRIDv2-trained MLP (`models/hand_gestures.npz`, `scripts/train_gestures.py`) when the file exists and `hand_gesture_model` is on, else from the joint-angle rules. The `HandGesture` values are unchanged: the 31 trained classes map onto them (`backend.hands.learned.TO_GESTURE`; unmapped classes such as `call`, `grip` and `no_gesture` are `other`).
* W4 P4 audio (2026-12-06): `SessionCreate.audio` / `Session.audio` (bool, default false; migration 0005) opts a session into sound monitoring. Browser ingest: the hello may carry `audio_sample_rate`; the ack gains `audio` (bool: sound accepted). Binary messages that start with the 4 bytes `VGA1` are sound, little-endian int16 mono PCM at that rate (max 256 KiB), never counted against the frame rate; every other binary message is a JPEG frame. File sessions use the video's own sound (PyAV). Protocols: `AudioSource.audio_until(ts)` (mono float32 16 kHz chunks with end timestamps) and `BrowserFrameSource.push_audio(pcm16, sample_rate, received_ts)`. New rule signals: `audio_active`, `sound_db` (dBFS or null), `sound_label` (str), `speech`, `whispering`, `phone_ring`, `background_noise`, `second_voice` (bools). `OverlayEvent.audio: {level_db, label, speech} | null`. exam_strict gains `speech_heard`, and exam_strict and security_strict gain `second_voice`, `whispering`, `phone_ring` and `background_noise`, all medium. Setting: `audio_enabled`; model `models/yamnet.tflite` (`download_models.py --only audio`).
* W4 P2 (2026-12-06): `SessionCreateIn.record` (bool, default false) saves the raw frames as an MP4 (no face blurring; deleted with the session and by the retention purge). `SessionOut` gains `record` and `recording` (`RecordingOut`: `url`, `started_at` = first frame, `duration_s`, `fps`, `width`, `height`, `codec` (`avc1` plays in browsers, `mp4v` is download-only), `gaps[]` of `{at_s, skipped_s}`), null until the session ends. Video second t shows session time `started_at + t` plus the gaps cut before t. Migration 0004 adds `sessions.record`.
* W4 P2b (2026-12-06): timeline `segments[]` and `anomalies[]` gain optional `frame_number` (a segment's first activity frame). Review feedback uses the live feed's item keys (`activity:<frame>`, `anomaly:<event id>`, `phone:<episode id>`), so marks made live and in review are one set.

* On connect the server immediately sends the latest `status` and the latest `activity` (if any).
* Client → server: `{"type":"ping"}` → `{"type":"pong"}`. Server closes with code 4401 (bad token), 4403 (forbidden), 4404 (no session).
* Skeleton edges for drawing: `POSE_CONNECTIONS` in `backend/core/types.py` (mirror it in `frontend/src/utils/pose.ts`).
* Severity colors: none → green `#16a34a`, low → yellow `#eab308`, medium → orange `#f97316`, high → red `#dc2626`.

## WebSocket: browser camera ingest `WS /ws/ingest/{id}?token=` (source_type = browser)

* Client first sends text `{"type":"hello","width":1280,"height":720,"fps":5}`.
* Then binary messages, each one JPEG frame (quality ~0.7, longest side ≤ 960 px), at most `target_fps` per second. The server drops frames if the pipeline is busy. The newest frame always wins.
* Server → client text: `{"type":"ack","accepted":true}` after hello, and `{"type":"throttle","fps":3}` if the client must slow down.
* Closing the ingest socket does **not** end the session. `PATCH status=completed` does, and so do 60 s without frames.
