# Contract change requests

Agents: append entries below (newest last). The lead reviews them at each merge.

Template:
## YYYY-MM-DD · stream X · short title
- **What:** file/type/field
- **Why:**
- **Proposed change:**
- **Workaround in place:**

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
