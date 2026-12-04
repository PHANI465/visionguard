# Webhooks

A webhook is an HTTPS endpoint of yours that VisionGuard `POST`s events to, as
they happen. Administrators manage them under **Settings → Webhooks** or over
`/api/v1/webhooks`.

```bash
curl -X POST http://localhost:8080/api/v1/webhooks \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"url":"https://hooks.example.com/visionguard",
       "event_types":["anomaly","session"],
       "min_level":"medium"}'
```

```json
{
  "id": "7c1f…",
  "url": "https://hooks.example.com/visionguard",
  "event_types": ["anomaly", "session"],
  "min_level": "medium",
  "is_active": true,
  "created_at": "2026-12-03T10:00:00Z",
  "secret": "whsec_…"
}
```

!!! danger "The secret is shown exactly once"
    `secret` appears only in the response to `POST /webhooks`. It is never
    returned again by `GET /webhooks`. Store it when you create the hook; if you
    lose it, delete the hook and create a new one.

Test a hook without waiting for a real event:

```bash
curl -X POST http://localhost:8080/api/v1/webhooks/7c1f…/test \
  -H "Authorization: Bearer $TOKEN"
# {"delivered": true, "status_code": 200, "latency_ms": 143.2, "error": null}
```

## What gets delivered

| `event_types` entry | Delivered when |
|---|---|
| `anomaly` | A severity band is entered or raised, or a rule newly fires — and the level is at least `min_level` (default `low`). |
| `activity` | The activity **label changes**. Not on every 1 Hz classification. |
| `session` | A session starts or ends. |

Overlay and status messages are never delivered: they are per-frame telemetry, not
events.

## The request

```http
POST /visionguard HTTP/1.1
Host: hooks.example.com
Content-Type: application/json
User-Agent: VisionGuard-Webhook/1
X-VisionGuard-Event: anomaly
X-VisionGuard-Delivery: 2e0a4b9c-1f3d-4a21-9c77-8e1b0a5d4f62
X-VisionGuard-Timestamp: 2026-12-03T10:00:29.481523+00:00
X-VisionGuard-Signature: sha256=9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08
```

The body is the event exactly as the WebSocket sends it, plus a `delivery_id`:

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
  "snapshot_url": "/api/v1/events/9b1c…/snapshot",
  "delivery_id": "2e0a4b9c-1f3d-4a21-9c77-8e1b0a5d4f62"
}
```

Note that `snapshot_url` is a **path**, relative to your VisionGuard base URL, and
fetching it needs an access token. Server-side paths are never included.

| Header | Contents |
|---|---|
| `X-VisionGuard-Event` | `anomaly`, `activity` or `session` — route on this before parsing. |
| `X-VisionGuard-Delivery` | Unique per delivery attempt set. Use it to deduplicate retries. |
| `X-VisionGuard-Timestamp` | ISO-8601 UTC send time, for freshness checks. |
| `X-VisionGuard-Signature` | `sha256=` plus the lowercase hex HMAC-SHA256 of the **raw request body** keyed with your secret. |

## Verifying the signature

Two rules decide whether verification works:

1. **Use the raw bytes.** Compute the HMAC over the body exactly as received.
   Re-serialising parsed JSON changes whitespace and key order and the signature
   will not match. VisionGuard serialises compactly
   (`separators=(",", ":")`), but do not rely on that — hash what arrived.
2. **Compare in constant time.** `hmac.compare_digest` / `crypto.timingSafeEqual`,
   never `==`.

### Python (FastAPI)

```python
import hashlib
import hmac
import json
import os
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI, Header, HTTPException, Request

app = FastAPI()
SECRET = os.environ["VISIONGUARD_WEBHOOK_SECRET"].encode()
MAX_AGE = timedelta(minutes=5)


def expected(body: bytes) -> str:
    return "sha256=" + hmac.new(SECRET, body, hashlib.sha256).hexdigest()


@app.post("/visionguard")
async def receive(
    request: Request,
    x_visionguard_event: str = Header(...),
    x_visionguard_delivery: str = Header(...),
    x_visionguard_signature: str = Header(...),
    x_visionguard_timestamp: str = Header(...),
) -> dict[str, str]:
    body = await request.body()  # raw bytes, before any JSON parsing

    if not hmac.compare_digest(expected(body), x_visionguard_signature):
        raise HTTPException(status_code=401, detail="bad signature")

    # Reject stale deliveries: the signature alone does not cover the timestamp,
    # so a captured request stays valid forever without this check.
    sent_at = datetime.fromisoformat(x_visionguard_timestamp)
    if abs(datetime.now(UTC) - sent_at) > MAX_AGE:
        raise HTTPException(status_code=401, detail="stale delivery")

    if already_processed(x_visionguard_delivery):  # your own idempotency store
        return {"status": "duplicate"}

    event = json.loads(body)
    handle(x_visionguard_event, event)
    return {"status": "ok"}
```

### Node (Express)

```js
import crypto from "node:crypto";
import express from "express";

const app = express();
const SECRET = process.env.VISIONGUARD_WEBHOOK_SECRET;
const MAX_AGE_MS = 5 * 60 * 1000;

// express.raw, not express.json: the signature covers the bytes as sent.
app.post(
  "/visionguard",
  express.raw({ type: "application/json", limit: "1mb" }),
  (req, res) => {
    const expected =
      "sha256=" + crypto.createHmac("sha256", SECRET).update(req.body).digest("hex");
    const received = req.get("X-VisionGuard-Signature") ?? "";

    const a = Buffer.from(expected);
    const b = Buffer.from(received);
    if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) {
      return res.status(401).send("bad signature");
    }

    const sentAt = Date.parse(req.get("X-VisionGuard-Timestamp") ?? "");
    if (!Number.isFinite(sentAt) || Math.abs(Date.now() - sentAt) > MAX_AGE_MS) {
      return res.status(401).send("stale delivery");
    }

    const deliveryId = req.get("X-VisionGuard-Delivery");
    if (alreadyProcessed(deliveryId)) return res.status(200).send("duplicate");

    const event = JSON.parse(req.body.toString("utf8"));
    handle(req.get("X-VisionGuard-Event"), event);
    res.status(200).send("ok");
  },
);
```

## Delivery semantics

- **Attempts.** One attempt plus `WEBHOOK_MAX_RETRIES` (3) retries, with
  exponential backoff of 0.5 s, 1 s, 2 s. Each attempt times out after
  `WEBHOOK_TIMEOUT_SECONDS` (5).
- **What is retried.** 5xx responses and network or timeout errors. **Any 4xx
  stops immediately** — if you reject a delivery as unauthorised, VisionGuard
  believes you.
- **Redirects are not followed.** Give the final URL.
- **At-least-once.** A delivery can arrive more than once; a timeout on your side
  after you committed looks like a failure here. Deduplicate on
  `X-VisionGuard-Delivery`.
- **Ordering is not guaranteed.** Deliveries run as concurrent background tasks
  (up to 16 in flight), so a slow endpoint never slows the pipeline — and two
  events can arrive out of order. Order by the event `timestamp` or
  `frame_number`, not by arrival.
- **Respond fast.** Acknowledge with a 2xx and do your work afterwards. Five
  seconds is the whole budget.
- **Failures are recorded.** Each hook stores `last_status`, `last_delivery_at`
  and a `failure_count` that resets on success, visible in the dashboard. A
  failing hook is not auto-disabled; it is for you to notice.

## The SSRF guard

Webhook URLs are attacker-interesting: an admin-supplied URL that the server
fetches is a classic pivot into a private network. So:

- Only `http` and `https` schemes are accepted.
- The hostname is resolved and **every** returned address must be globally
  routable and non-multicast. Loopback, RFC1918, link-local, carrier-grade NAT and
  IPv6 unique-local addresses are all rejected, including via IPv4-mapped IPv6.
- The check runs **on every delivery attempt**, not only when the hook is
  created. A DNS record that resolves publicly today and to `169.254.169.254`
  tomorrow is caught at delivery time.
- A blocked target is **not retried** — it will not spontaneously become safe.

To deliver to something inside your own network, set
`WEBHOOK_ALLOW_PRIVATE_TARGETS=true`. Do that only when VisionGuard itself is on
an isolated network, and understand that you are removing the guard, not
narrowing it.

!!! tip "A hook that will not save is often DNS"
    `https://hooks.example.com/...` is rejected if that hostname does not resolve
    at all, with "Webhook targets must resolve to public addresses". Check
    resolution from the API container, not from your laptop:
    `docker compose -f docker-compose.prod.yml exec api python -c "import socket; print(socket.getaddrinfo('hooks.example.com', 443))"`.
