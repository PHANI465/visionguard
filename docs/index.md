# VisionGuard

VisionGuard watches a single video feed — a webcam, the browser's own camera, an
uploaded file or an RTSP stream — and answers two questions, continuously:

1. **What is this person doing?** One of nine activity labels per second:
   focused work, reading, writing, talking, phone use, looking away, reaching,
   idle, absent, or multiple people in frame.
2. **Is anything wrong?** A severity score from 0 to 1, built from explicit rules
   you can read and edit, plus a per-session statistical baseline of how this
   person normally sits and looks at the screen.

Everything runs on a CPU. There is no GPU anywhere in the stack, and no frame
leaves the machine unless you configure a webhook.

![The monitor page during a live session](assets/monitor.png){ loading=lazy }

## What it is for

The five built-in [rule profiles](rules.md) describe the situations it was built
around: exam proctoring, voluntary workplace focus monitoring, personal focus
tracking, unattended-area security, and call-centre agent monitoring. They differ
only in configuration, not in code — which signals are watched, how long a
condition has to hold, and how severe it is.

## How it works, in one paragraph

Frames arrive at a target rate (5 FPS by default). Three perception branches run
in parallel threads on each frame: MediaPipe pose (33 landmarks), MediaPipe face
landmarks (head pose, iris offset, eye and mouth openness), and YOLOv8s object
detection through OpenVINO, with a CLIP stage that recognises partly visible
phones and books on the subject's body. Fusion turns all of that into a
114-float feature vector plus a set of named, human-readable
[signals](rules.md#signal-reference). A classifier labels a six-second window
once a second. The anomaly scorer takes the maximum severity of the rules that
are currently satisfied, compares the frame against the session baseline, smooths
the result, and emits an event when a severity band is entered. Events go to
Postgres, to the dashboard over a WebSocket, and to your webhooks.

[Read the architecture page](architecture.md) for the diagram and the threading
model.

## Measured behaviour

These are the numbers from the quality runs on this project's own eight test
clips and a 16 GB, GPU-less laptop (Intel i5-1240P). They are not vendor claims;
the evidence is in the stream reports under `docs/plan/reports/`.

| | Result |
|---|---|
| Latency per frame, p95 | 128 ms (budget: 150 ms); 124 and 131 ms in two later runs with hand tracking added |
| Throughput headroom at 5 FPS | ~10.5 FPS of capacity |
| Activity accuracy, 8 labelled clips | 90.8 % (396/436) from the classifier; 83.7 % (365/436) as shown, after [smoothing](pipeline/activity.md#measured-accuracy) |
| Phone visible, recall during phone use | 79 % overall; 90 % on the clip with a clearly held phone |
| Gaze off-screen, recall while looking away | 92 % |
| Second person, recall | 98 % |
| False phone detections during focused work | 1.5 % of frames |

## Limits worth knowing before you deploy

- **A head-and-shoulders webcam framing hides the hands.** Reaching, and part of
  writing and reading, depend on seeing the wrists. If the camera crops at the
  shoulders, those labels degrade. Frame the desk.
- **Three object classes are declared but never fire**: earbuds, cheat sheets and
  "unauthorized device" have no COCO equivalent, and stay false until someone
  fine-tunes a detector (`scripts/finetune_detector.py` ships for exactly that).
- **A chest logo on a shirt is occasionally read as a phone.** The exam profile
  compensates by requiring a phone to stay visible for 2 seconds.
- **The trained GRU classifier is not deployed.** It lost to the deterministic
  heuristic on leave-one-clip-out evaluation (59 % against 91 %), and a gate keeps
  it out until it wins. See [Activity classification](pipeline/activity.md#the-gru-and-why-it-is-not-in-use).
- **One API process owns its pipelines.** Scaling to multiple API replicas needs
  sticky routing per session; see [Deployment](deployment.md#scaling-and-its-limits).
- **No emotion, stress or deception analysis.** Deliberately: it needs frame rates
  this pipeline does not run at, and in the EU it is prohibited in exactly the
  workplace and education settings this software targets. See
  [Privacy and compliance](privacy.md).

## Where to go next

<div class="grid cards" markdown>

- :material-rocket-launch: **[Getting started](getting-started.md)** — run it
  locally on Windows, macOS or Linux, from an empty clone to a live session.
- :material-sitemap: **[Architecture](architecture.md)** — components, data flow,
  threads and backpressure.
- :material-tune: **[Rule profiles](rules.md)** — the signal catalog and every
  built-in rule, generated from the code.
- :material-docker: **[Deployment](deployment.md)** — the production compose
  stack, environment variables, backups and TLS.

</div>

## Licence

VisionGuard is **AGPL-3.0**, because Ultralytics YOLO (used for object detection)
is AGPL-3.0 and VisionGuard links against it. That is fine for an open-source or
portfolio project. A closed commercial deployment needs either an Ultralytics
enterprise licence or a detector swap. See [License](license.md).
