# WebSockets

Two native WebSockets. Not Socket.IO — a Socket.IO client cannot talk to either
of these.

| Socket | Direction | Purpose | Minimum role |
|---|---|---|---|
| `/ws/session/{session_id}?token=` | server → client | Live activity, alerts, overlay and pipeline status | `viewer` |
| `/ws/ingest/{session_id}?token=` | client → server | Browser-camera JPEG frames | `monitor` |

Both authenticate with `?token=<access_token>` in the query string, because the
browser WebSocket API cannot set an `Authorization` header. The token is a normal
short-lived access token; get a fresh one before connecting.

Both are **outside** `/api/v1`. Through nginx they are at
`ws://localhost:8080/ws/...`. Don't hardcode that: a session's
`websocket_url` and `ingest_url` fields give you the right URL, derived from
`PUBLIC_BASE_URL` (`wss://` when it is `https://`).

## Close codes

The server **accepts first, then closes** with a code, because a browser cannot
read the body of a rejected handshake but can read a close code.

| Code | Meaning |
|---|---|
| `4400` | Malformed message (ingest: expected a `hello` first) |
| `4401` | Missing, invalid or expired token |
| `4403` | Authenticated, but the role is insufficient |
| `4404` | No such session, or not an active browser session (ingest) |

Treat `4401` as "refresh the token and reconnect once"; treat `4403` and `4404` as
terminal, and stop reconnecting.

## Live events — `/ws/session/{id}`

Every message is JSON with `type`, `session_id` and `timestamp`. The exact models
are in `backend/core/events.py`.

**On connect** the server immediately replays the cached latest `status` and the
cached latest `activity`, if any, so a reconnecting client is never blank while
waiting for the next frame. Then it streams live from the Redis channel for that
session.

### `activity` — once per stride (1 Hz by default)

```json
{
  "type": "activity",
  "session_id": "3f2e…",
  "timestamp": "2026-12-03T10:00:25Z",
  "label": "focused_work",
  "confidence": 0.91,
  "changed": false,
  "probabilities": { "focused_work": 0.91, "phone_use": 0.04, "idle": 0.05 },
  "model": "heuristic-v2",
  "frame_number": 125
}
```

`changed` is true only when the label differs from the previous one — useful for
driving a ticker without diffing. `model` tells you which classifier produced it
(`heuristic-v2` today, `gru-v1` or `hybrid-v1` if a trained model ever passes its
gate).

### `anomaly` — when a severity band is entered or a rule fires

```json
{
  "type": "anomaly",
  "session_id": "3f2e…",
  "timestamp": "2026-12-03T10:00:29Z",
  "event_id": "9b1c…",
  "severity": 0.82,
  "level": "high",
  "flags": ["phone_detected", "phone_in_hand"],
  "new_flags": ["phone_in_hand"],
  "rule_score": 0.85,
  "deviation_score": 0.21,
  "activity_label": "phone_use",
  "frame_number": 147,
  "snapshot_url": "/api/v1/events/9b1c…/snapshot"
}
```

`snapshot_url` is `null` unless `SAVE_FLAGGED_FRAMES=true`. It needs the bearer
header, so fetch it with your authenticated client and render the blob — it is not
a plain `<img src>`.

Severity colours used by the dashboard: none `#16a34a`, low `#eab308`, medium
`#f97316`, high `#dc2626`.

### `overlay` — one per processed frame, never persisted

```json
{
  "type": "overlay",
  "sequence": 130,
  "width": 960,
  "height": 540,
  "persons": [
    { "track_id": 1, "keypoints": [[0.51, 0.32, 0.99], "… 33 total …"],
      "bbox": [0.3, 0.1, 0.7, 0.95] }
  ],
  "face": { "bbox": [0.45, 0.15, 0.58, 0.35], "yaw": -12.5, "pitch": 3.1,
            "roll": 1.0, "gaze_region": 4, "off_screen": false, "eyes_closed": false },
  "objects": [
    { "label": "phone", "confidence": 0.77, "bbox": [0.6, 0.5, 0.7, 0.65], "track_id": 3 }
  ],
  "hands": [
    { "landmarks": [[0.62, 0.55], "… 21 total …"], "side": "right",
      "gesture": "open_palm", "primary": true }
  ],
  "audio": { "level_db": -38.2, "label": "speech", "speech": true },
  "severity": 0.41,
  "level": "low"
}
```

All coordinates are normalised to 0..1; multiply by the element you are drawing
on, not by `width`/`height` (those tell you the source aspect ratio). Keypoints
are `[x, y, visibility]` in MediaPipe's 33-landmark order; the skeleton edges are
`POSE_CONNECTIONS` in `backend/core/types.py`, mirrored in
`frontend/src/utils/pose.ts`.

`hands` carries MediaPipe's 21 hand landmarks as `[x, y]`, the side, and the
gesture (`open_palm`, `fist`, `point`, `peace`, `thumb`, `middle_finger`, `pinch`
or `other`). `primary` marks the hands of the person being monitored. `audio` is
`null` unless the session listens for sound. `level_db` is the loudness of the
last second in dBFS, and `label` names what was heard, such as `speech`,
`whispering`, `ringing`, `noise` or `quiet`.

!!! warning "Overlays are the first thing dropped"
    Under backpressure the event bus discards overlay messages before anything
    else — see [Backpressure](architecture.md#backpressure). Use `sequence` to
    detect gaps and simply draw the newest overlay you have. Never accumulate
    them, and never infer a duration from how many you received.

### `status` — at least every 2 s, and on every state change

```json
{
  "type": "status",
  "state": "calibrating",
  "fps": 4.9,
  "latency_ms_p50": 61.0,
  "latency_ms_p95": 118.0,
  "baseline_progress": 0.45,
  "frames_processed": 140,
  "frames_dropped": 0,
  "message": null,
  "framing": {
    "phase": "checking",
    "checks": [
      { "id": "face", "ok": true, "required": true },
      { "id": "position", "ok": true, "required": true },
      { "id": "distance", "ok": false, "required": true },
      { "id": "shoulders", "ok": true, "required": true },
      { "id": "hands", "ok": false, "required": false }
    ],
    "hold_progress": 0.0,
    "zone": [0.25, 0.12, 0.75, 0.70],
    "face_height": [0.12, 0.60]
  }
}
```

`state` is `starting`, `calibrating`, `running`, `reconnecting`, `stopped` or
`error`. `calibrating` means the statistical baseline is still collecting clean
frames — **rules are already active**, only the deviation score waits.
`baseline_progress` drives the calibration bar. `message` carries the reason for a
terminal state, or a baseline calibration failure.

`frames_dropped` counts frames the source discarded because the pipeline was
busy. A steady rise means you are asking for more FPS than this machine can do.

`framing` is set for live sources (webcam, browser, RTSP) and `null` for files.
It drives the camera setup step:

- `checking`: setup. Nothing is monitored yet. Once every required check has
  held for 2 s (`hold_progress` counts 0 → 1), monitoring starts.
- `ok`: monitoring.
- `readjust`: the person has been outside the framing range for 3 s. Monitoring
  continues, the `framing_readjust` rule raises a low alert, and the dashboard asks
  them to move back.
- `moved`: the camera itself moved. Monitoring pauses until the view settles.

`zone` is the one framing range for the whole session: the face centre must stay
inside `(x1, y1, x2, y2)`, and the face box height must stay within the
`face_height` share of the frame. A status message is also sent whenever
`framing` changes.

### `session` — lifecycle

```json
{ "type": "session", "event": "ended", "status": "completed",
  "total_frames": 1420, "message": null }
```

`event` is `started` or `ended`; `status` is `active`, `completed` or `error`.

### Keepalive

Send `{"type":"ping"}`; the server replies `{"type":"pong"}`. The dashboard pings
every 20 s. This keeps intermediaries from reaping an idle socket — nginx is
configured with a 3600 s read timeout for `/ws/`, but corporate proxies are
often less patient.

## Reconnect guidance

The dashboard's `useLiveSession` hook does this, and you should too:

1. **Exponential backoff with jitter**, starting around 1 s, capped at about 30 s.
   Reset the delay after a connection survives a few seconds.
2. **Do not retry `4403` or `4404`.** The first means the role is wrong, the
   second that the session does not exist. Retrying cannot help.
3. **On `4401`, refresh the access token once**, then reconnect with the new one.
   A stale `?token=` is the most common cause of a reconnect loop.
4. **Rely on the replay.** The cached `status` and `activity` arrive first on
   every connect, so you do not need to backfill state yourself.
5. **Backfill history over REST, not the socket.** The socket is live-only:
   `GET /sessions/{id}/events` and `GET /sessions/{id}/timeline` are the record.
   Nothing is lost by a disconnect — activity and anomaly events are persisted
   before they are published.
6. **Ignore unknown `type` values.** New message types may be added; a client
   that throws on one it does not know will break on upgrade.

## Browser-camera ingest — `/ws/ingest/{id}`

Only for sessions created with `source_type: "browser"`. This is how the
dashboard streams your own webcam, and it works even when the backend is in a
container that cannot see any camera.

```mermaid
sequenceDiagram
    participant C as Browser
    participant S as Server
    C->>S: WS connect /ws/ingest/{id}?token=
    C->>S: {"type":"hello","width":1280,"height":720,"fps":5,"audio_sample_rate":48000}
    S-->>C: {"type":"ack","accepted":true,"audio":true}
    loop at most target_fps per second
        C->>S: binary JPEG frame
    end
    opt the session was created with audio: true
        C->>S: binary "VGA1" + int16 PCM, about every 250 ms
    end
    S-->>C: {"type":"throttle","fps":5}
    note over C,S: sent when the client exceeds 1.5x target_fps
    C->>S: close
    note over S: the session keeps running
```

Requirements:

- Send the text `hello` **first**, within 10 s, or the server closes with `4400`.
- Then send **binary** messages, one JPEG per frame. Quality around 0.7, longest
  side at most 960 px. Text frames after `hello` are ignored.
- A frame larger than **2 MB** is dropped.
- **Sound** (sessions created with `audio: true`): put `audio_sample_rate` in the
  `hello`. The `ack` says `"audio": true` when the server will listen. Then send
  binary messages that start with the 4 ASCII bytes `VGA1`, followed by mono
  little-endian int16 PCM at that rate (8–96 kHz; at most 256 KiB per message).
  These are never counted against the frame rate. Any other binary message is a
  JPEG. The server resamples to 16 kHz, classifies each second (speech,
  whispering, ringing, noise) and discards the samples.
- Stay at or below the session's `target_fps`. Above 1.5× it, the server sends
  `{"type":"throttle","fps":N}` at most once every 5 s. Honour it: frames beyond
  the pipeline's capacity are discarded anyway, because the source keeps only the
  newest.
- **Closing the ingest socket does not end the session.** Only
  `PATCH /sessions/{id} {"status":"completed"}` does — or 60 s with no frames, which
  ends it with "Browser idle for more than 60 seconds".

The overlay for a browser session is drawn in the browser over the local
`<video>` stream using the `overlay` messages. For server-side sources (webcam,
RTSP, file) there is no local stream, so use the MJPEG preview instead:
`GET /api/v1/sessions/{id}/preview.mjpg?token=`, which renders the overlay
server-side.
