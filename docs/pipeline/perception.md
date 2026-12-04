# Perception

Three branches run on every frame, in parallel, each in its own thread
(`backend/perception/perceptor.py`). They never see each other's output except for
one deliberate link: the face branch asks the pose branch which face belongs to
the subject.

All coordinates are normalised to `[0, 1]` against the frame, angles are in
degrees, and every threshold on this page lives in a named frozen dataclass — the
names are given so you can find and change them.

## Pose — MediaPipe BlazePose

`backend/pose/backend.py`, `backend/pose/features.py`

MediaPipe Pose Landmarker returns 33 landmarks per person, each with `x`, `y`, a
relative depth `z` and a visibility score. `POSE_MODEL` picks the `lite`, `full`
(default) or `heavy` task file; `POSE_MAX_PERSONS` caps how many skeletons are
returned (default 2, so a bystander is noticed).

Two post-processing steps matter:

- **Duplicate suppression.** At 5 FPS, MediaPipe sometimes returns two skeletons
  for one person with nearly the same nose position. They are collapsed, with the
  distance measured in ear-span units (`PoseThresholds.duplicate_head_widths`).
  Before this existed, a person holding a book reliably produced a `second_person`
  alert at high severity.
- **Primary-subject ordering.** The person whose box is largest and closest to the
  frame centre comes first (`primary_score`), and every derived feature describes
  that person.

`compute_pose_features` then derives the signals the rest of the system uses. All
distances are divided by shoulder width, which removes camera distance from the
picture.

| Derived value | How |
|---|---|
| `shoulder_angle_deg` | Shoulder line against horizontal, with endpoints ordered by image x so a level frontal subject reads zero. |
| `torso_lean_deg` | Shoulder midpoint to hip midpoint against vertical; falls back to nose-to-shoulder-midpoint when the hips are out of frame. |
| `body_yaw_proxy` | Left/right shoulder depth difference over shoulder width, clipped to ±1. |
| `hand_near_face` | A wrist or index finger within `near_face = 0.8` shoulder widths of the nose. |
| `hand_near_ear` | A wrist within `near_ear = 0.6` shoulder widths of an ear **and** above that shoulder. The phone-call pose. |
| `reaching` | Arm extension above `extended = 0.85` with the wrist more than `outside_span = 0.5` shoulder widths beyond the shoulder line. |
| `posture` | `turning` if \|yaw proxy\| > 0.35; otherwise `slouching` if lean > 20° or the nose sits lower than `nose_height = 0.35` shoulder widths above the shoulder line; otherwise `upright`. |

Thresholds: `PoseThresholds` in `backend/pose/features.py`. Landmarks are
considered usable at `visibility >= 0.5`.

!!! warning "Hands below the frame"
    A typical laptop webcam frames head and shoulders. MediaPipe clamps
    off-frame landmarks to the frame edge, so both wrists sit at `y = 1.0` on
    80–97 % of frames in that framing. `reaching` then cannot be observed at all,
    and writing detection leans entirely on head pitch. If hand activities matter
    to you, frame the desk.

## Face and gaze — MediaPipe Face Landmarker

`backend/gaze/face.py`, `backend/gaze/estimator.py`

The face landmarker runs on the **full frame**, independently of pose, and returns
478 landmarks plus a facial transformation matrix per face (up to
`FACE_MAX_FACES`). Head angles come from that matrix, decomposed as
`R = Rz(-roll) · Ry(yaw) · Rx(-pitch)` with the columns normalised first, and
gimbal lock resolved by choosing roll = 0.

From the landmarks:

- **Iris offset** (`iris_dx`, `iris_dy`, each −1..1): each iris centre against its
  own eye rim, averaged over both eyes, with positive `dy` meaning looking up.
- **Eye aspect ratio** (`ear`) and **mouth aspect ratio** (`mar`), computed in
  pixel space so a non-square frame does not distort them. Eyes count as closed
  below `closed_ear = 0.2`, or when the landmarker's own blink score exceeds 0.5.
- **Face association.** When pose found someone, the face whose box contains the
  most of that person's nose and ear landmarks wins; otherwise the largest face
  does (`primary_face`). Every detected face's box is kept in `face_boxes`, which
  is what lets snapshot blurring cover bystanders.

### Gaze, and why it is relative

Absolute gaze direction is meaningless without knowing where the camera sits. So
the estimator learns a per-session neutral: it collects head-plus-iris angles
while the subject is **near frontal** (within `frontal_yaw = 15°` and
`frontal_pitch = 12°`), over at most `BASELINE_WINDOW_SECONDS`, needs at least
`min_calibration_samples = 5` of them, and takes the median. The 3×3
`gaze_region` grid (`cell_yaw = 12°`, `cell_pitch = 10°`, cell 4 = centre) and
the off-screen test are then measured **against that median**, which absorbs
camera placement.

Three guards keep the calibration honest, all learned the hard way:

1. Only near-frontal samples are collected, so a subject who spends the first
   minute looking at a phone cannot teach the system that sideways is normal.
2. An **absolute** yaw/pitch guard always applies on top of the relative test
   (`absolute_yaw = 30°`, `absolute_pitch = 25°`), so a poisoned baseline cannot
   hide a clearly averted head.
3. `gaze_stability` is `1 − deviation/15°` over the last 10 face frames, so a
   steady gaze is distinguishable from a wandering one.

When there is **no face at all** but pose found a person, a coarse head direction
is estimated from the nose position relative to the ear midpoint, scaled by an
assumed nose protrusion (`nose_depth_ratio = 0.55` of ear-to-ear width). That only
sets `off_screen`, never the fine-grained angles. This is what lifted off-screen
recall during looking-away from 37 % to 92 %.

Thresholds: `GazeThresholds` in `backend/gaze/estimator.py`.

## Objects — YOLOv8s INT8, plus a CLIP region stage

`backend/objects/detector.py`, `backend/objects/region.py`,
`backend/objects/lenses.py`, `backend/objects/classes.py`

### The detector

The default is **YOLOv8s exported to an INT8 OpenVINO IR at 480 px**
(`OBJECT_MODEL=yolov8s_480_int8`, `OBJECT_IMGSZ=480`), chosen from a candidate
matrix as the only option that improved phone and book recall inside the 150 ms
latency budget. `OBJECT_BACKEND=auto` prefers the OpenVINO IR, then ONNX, then
the PyTorch weights. YOLOv8n at 640 px stays exported as a fallback
(`OBJECT_MODEL=yolov8n OBJECT_IMGSZ=640`).

!!! danger "`OBJECT_IMGSZ` must match the export"
    An OpenVINO IR is exported for one input shape. Running a 480 px IR at 640
    silently loads a mismatched graph. `scripts/download_models.py` refuses to
    finish if `OBJECT_MODEL` does not name the IR it just produced.

Detection runs through Ultralytics' tracker (ByteTrack), so detections carry
`track_id`. COCO class names are mapped onto VisionGuard's `ObjectClass`
enumeration in `backend/objects/classes.py`; `person` detections are separated out
and counted rather than reported as objects.

Three classes are declared and never fire: `earbuds`, `cheat_sheet` and
`unauthorized_device` have no COCO equivalent. They stay `false` until a
fine-tuned detector exists — `scripts/finetune_detector.py` ships for that.

### The CLIP region stage

COCO-trained detection fails on the case that matters most here: the **back** of a
phone held at chest height, large and cut off by the frame edge, or small against
the torso. On this project's clips, COCO YOLO found at most 4 of 17 such phones
and 3 of 11 books.

So a second stage classifies the subject's near field zero-shot with a frozen
**CLIP ViT-B/32** (MIT-licensed ONNX weights in `models/clip/`):

1. Crop the primary person's torso and below — from `torso_start = 0.45` of the
   box height down to `below_person = 0.4` past its bottom, widened by
   `horizontal_margin = 0.15`.
2. Embed the crop and compare it against pre-computed text embeddings for a fixed
   prompt vocabulary that **includes negatives**: a shirt, a person at a desk, an
   empty room, hands on a keyboard, a game controller, a remote, a desktop screen,
   a coffee cup, a sheet of paper.
3. Accept the class only if it is the most likely prompt group **and** holds at
   least `minimum_posterior = 0.5` of the probability mass.

This stage supplies **class evidence only**. Its crop is not an object box, which
is why `RegionObjects.visible_scores` is separate from `detections` and why
region-only evidence can set `phone_visible` without setting `phone_near_hand`.

**Lens proposals.** A phone's rear camera array can occupy a few pixels. The
`camera_patch` detector (`backend/objects/lenses.py`) looks for the geometry — two
similarly sized dark MSER regions of lens-like roundness, plus an off-axis
flash/sensor, preferably sitting in a uniform case ring — and returns a magnified
patch around it. **A geometric match is never evidence by itself**: CLIP must
confirm the magnified patch against its own prompt set at the stricter
`patch_posterior = 0.65`. An earlier version treated the geometry as a detection
and was removed.

**Cost control.** The region stage runs in its own single-thread executor, one
frame behind, on the *previous* frame's person box, and its result is reused while
nothing changes: within `reuse_seconds = 0.6`, if a 32×32 thumbnail of the crop
differs by at most `max_mean_pixel_change = 5` grey levels, and the new person box
still overlaps the old one by `min_region_iou = 0.7`. The cost is 0.2 s of lag on
object class evidence.

Thresholds: `RegionSettings` in `backend/objects/region.py`, `LensGeometry` in
`backend/objects/lenses.py`.

### The evidence hold

Handheld objects blink out: a hand turns, motion blurs, the frame edge cuts in. At
5 FPS a one-frame miss is not evidence that the object left the room. `EvidenceHold`
(in `backend/objects/detector.py`) keeps phone and book evidence for
`seconds = 1.0` after it was last seen — but only under three conditions:

- the evidence was confirmed on `confirm_frames = 2` **consecutive** frames, so a
  single-frame false positive is never stretched;
- nothing contradicts it: a frame that positively shows the *other* handheld class
  (a book where the phone was) ends the hold immediately;
- the age is measured on **frame timestamps**, so a file replay holds for the same
  1.0 s of video that a live session would.

This moved phone recall during phone use from 58 % to 79 %, for about 1 % more
false positives.

## Fusion, briefly

`backend/perception/fusion.py` turns the three branch results into the
114-float feature vector and the named `Signals`. The judgements that need more
than one branch happen here:

| Decision | Rule |
|---|---|
| Phantom person | A pose with no face **and** no YOLO person box is dropped: the empty chair stops being a person. |
| `person_count` | The maximum of YOLO person boxes, faces and poses — so a subject turned away, whom YOLO still sees, stays present. Absence recall went from 40 % to 99 %. |
| `phone_near_hand` | A phone box, padded by `phone_padding = 0.25`, containing a wrist, index or thumb landmark. |
| `phone_near_face` | A phone box within `phone_face_heights = 1.0` face heights of the face box. |
| `second_screen_visible` | A screen detection wider than `min_screen_width = 0.2` of the frame. A 24-inch monitor beside a laptop is ~45 %; the two monitors on a wall 3 m behind the subject are 8–15 % and are ignored. |
| `gaze_off_screen` | Only when someone is present: `person_count > 0 and gaze.off_screen`. |

Thresholds: `FusionThresholds` in `backend/perception/fusion.py`.

## Failure handling

Each branch is wrapped by `_Branch.run`. An exception is logged with the branch
name, the branch returns an empty result for that frame, and after
`RecoveryLimits.consecutive_failures = 10` consecutive failures the backend is
closed and rebuilt on the next frame. A wedged model degrades the session instead
of ending it, and `DefaultPerceptor.failures` exposes the running count per
branch.

## How well it works

From `scripts/evaluate_pipeline.py` over eight labelled clips (full tables in
`docs/plan/reports/A2-perception-quality.md`):

| Signal | Recall | False positives |
|---|---:|---:|
| `phone_visible` during phone use | 79 % overall, 90 % on the clearly-held-phone clip | 1.5 % during focused work |
| `person_count >= 2` during multiple people | 98 % | 0 % |
| `gaze_off_screen` during looking away | 92 % | 1.1 % |
| `book_visible` during reading | 87 % | — |
| No person detected during absence | 99 % | 0 % |

Generalisation to 24 other people and rooms (the OEP dataset, 0.5 FPS, no
fine-tuning) is markedly weaker: `phone_visible` 73 %, `person_count >= 2` 49 %,
`gaze_off_screen` 49 %. Treat the clip numbers as "works in this room", not as a
general accuracy claim. Details and the false-positive analysis are in
`docs/plan/reports/A2-oep-eval.md`.
