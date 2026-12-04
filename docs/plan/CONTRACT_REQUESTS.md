# Contract change requests

Agents: append entries below (newest last). The lead reviews them at each merge.

Template:
## YYYY-MM-DD Â· stream X Â· short title
- **What:** file/type/field
- **Why:**
- **Proposed change:**
- **Workaround in place:**

## 2026-12-03 Â· Stream A Â· Type the vector argument of make_fused

- **What** â€” `backend/core/testing.py:49` uses bare `np.ndarray`.
- **Why** â€” With the resolved ML extra, repository-wide strict mypy reports a missing generic type argument.
- **Proposed change** â€” Annotate the parameter as `vector: np.ndarray[Any, Any] | None = None`. The helper already imports `Any` and converts the input to float32.
- **Workaround in place** â€” Stream A checks its packages, scripts, and tests directly with strict mypy. All runtime tests can use the existing helper.

## 2026-12-03 Â· stream B Â· all detected face boxes for flagged snapshots

- **What** â€” `backend/core/types.py`, `GazeResult`.
- **Why** â€” The snapshot store accepts a sequence of face boxes, while gaze currently exposes only the primary box. A frame with two detected faces therefore cannot be blurred reliably through the v1 interface.
- **Proposed change** â€” Add `face_boxes: list[BBox] = field(default_factory=list)` at the end of `GazeResult`. Have Stream A populate it for every detected face and retain `face_bbox` for the primary overlay.
- **Workaround in place** â€” Use the available boxes and emit the event without an image if blurring is enabled and their count is below the detected face count.

## 2026-12-03 Â· stream B Â· source drop counter and browser idle age

- **What** â€” `backend/core/protocols.py`, `FrameSource` and the browser ingest interface.
- **Why** â€” Status messages need a cumulative count of dropped frames. A browser timeout must distinguish a quiet connection from an idle session, including before its first frame.
- **Proposed change** â€” Specify a read-only `frames_dropped: int` on sources and `last_frame_age_s: float` on a browser-specific protocol alongside `push_jpeg(data, received_ts)`. Define age as seconds since open until the first frame arrives.
- **Workaround in place** â€” Stream B reads these attributes structurally. The drop count defaults to zero when unavailable. Browser expiry uses the source-reported age from Brief A.
