# Activity classification

A window of `ACTIVITY_WINDOW_FRAMES` frames (30, i.e. 6 s at 5 FPS) is classified
every `ACTIVITY_STRIDE_FRAMES` frames (5, i.e. once a second). The window is
maintained by the session runner and passed to whichever classifier is active;
both classifiers satisfy the same `ActivityClassifier` protocol.

## The labels

<!-- generated: activity-labels -->

`absent` and `multiple_people` are **counting facts, not learned patterns**. They
are derived from presence and head counts and always override a trained model —
there is no scenario where a model should outvote "nobody is in the frame".

The focus score the dashboard and the session report show is derived from these
labels: `100 × seconds(focused_work + reading + writing) / seconds(everything
except absent)`.

## The heuristic classifier (`heuristic-v2`)

`backend/activity/heuristic.py`. This is what runs today. It needs no training
data, and on this project's eight labelled clips it is the more accurate of the
two classifiers by a wide margin.

### How a label is chosen

1. **Trim to the evidence window.** Only frames within
   `evidence_seconds = 1.25` of the newest frame are considered. The 30-frame
   window is kept for the GRU and for motion differencing, but the decision is
   made on the last second and a quarter — that is what makes a label change land
   within 2 s of the real transition at any stride phase.
2. **Compute a support fraction per condition.** Each condition is evaluated per
   frame and reduced to the fraction of frames in the evidence window where it
   held. Support is therefore always 0..1 and directly comparable to a cutoff.
3. **Walk the conditions in priority order.** The first condition whose support
   reaches its cutoff wins. The order is the priority: `absent`,
   `multiple_people`, `phone_use`, `looking_away`, `talking`, `reaching`,
   `reading`, `writing`, `idle`.
4. **Fall back to `focused_work`**, whose score is `1 − max(all other scores)`. A
   subject present, facing the screen and doing nothing unusual produces no
   positive evidence for anything, so focused work wins by default.
5. **Apply a release margin.** The label held last time needs
   `release_margin = 0.08` less support than usual to be re-elected. This is plain
   hysteresis, and it is why labels do not flicker between two near-tied
   candidates.

Confidence is `(1 + support) / 2`, so it ranges 0.5..1.0 and never claims
certainty from a bare majority. Reported probabilities are the per-label scores
normalised to sum to 1.

### The conditions, and the thresholds that define them

| Label | Condition | Cutoff |
|---|---|---:|
| `absent` | Neither pose nor face present. | 0.60 |
| `multiple_people` | `max(person_count, face_count) >= 2`. | 0.40 |
| `phone_use` | Phone near a hand or the face, or a phone visible while a hand is at the face or ear. | 0.30 |
| `phone_use` | A hand held at the ear (the phone-call pose, phone unseen). | 0.50 |
| `phone_use` | A phone merely **visible** — no hand link needed. | 0.80 |
| `looking_away` | Yaw ≥ 23°, pitch ≥ 18° up, a profile view, or gaze off-screen / pitch < −32° while not reading or writing. | 0.50 |
| `talking` | Mouth aspect ratio with standard deviation > 0.08 around a mean > 0.15. | > 0 |
| `reaching` | The pose `reaching` signal. | 0.30 |
| `reading` | A book is visible. | 0.40 |
| `reading` | Head steadily down (pitch < −14°, head angle σ ≤ 5°) with both hands within 1.25 shoulder widths of each other. | 0.60 |
| `writing` | Head down (pitch < −20°) or nose at desk height with wrists below desk level, **and** either desk-level hands or writing-range wrist motion. | 0.50 |
| `idle` | Eyes closed. | 0.70 |
| `idle` | Almost no body motion (mean landmark speed < 0.04 shoulder widths/s) while slouching with unsteady gaze. | 0.50 |

All of these live in `HeuristicThresholds` in `backend/activity/heuristic.py`.

### Three decisions worth explaining

**The sustained-phone rule.** A phone visible on at least `phone_sustained = 0.8`
of the evidence window counts as phone use *even with no hand link*. In a
head-and-shoulders webcam framing the hands are usually below the frame, so the
hand link often cannot be observed at all. Below that fraction a phone still
needs a hand or face link, so a brief detection — including the occasional shirt
logo that CLIP misreads — does not relabel focused work.

**Looking down is not looking away.** Gaze-off-screen only contributes to
`looking_away` when the subject is neither reading nor writing. Looking down at a
page is the single most common false positive in this domain, and separating them
moved looking-away accuracy from 29 % to 95 % on the relevant clip.

**A profile view is detected geometrically.** Head angles need a face; when the
subject turns far enough, the face landmarker loses them. So `looking_away` also
fires when the nose projects *outside* both ears in x and the two ears differ in
relative depth by more than `ear_depth_difference = 0.3`.

### Motion

`_motion` differences consecutive frames' pose blocks, divided by the **frame
timestamp delta**, never by a wall-clock interval. It returns two values: the
fraction of intervals showing writing-range wrist motion (between
`wrist_min_speed = 0.02` and `wrist_max_speed = 0.8` shoulder widths per second,
with the wrist below the shoulder), and the mean landmark speed used for the idle
test. Frames where the pose is missing are skipped rather than counted as
stillness.

## The GRU, and why it is not in use

`backend/activity/model.py`, `backend/activity/_gru.py`.

The trained alternative is small enough to train on a laptop CPU: a 2-layer GRU,
64 hidden units, over the 114-float frame vectors **concatenated with their
first differences** (so 228 inputs), with a linear head to the 10 labels. The
checkpoint carries its own feature `schema_version`, window, stride,
normalisation statistics and evaluation metrics, and loading refuses a checkpoint
whose schema version does not match the code.

`build_classifier` (`backend/activity/hybrid.py`) looks for
`models/activity_gru_loco.pt` and wires up the hybrid **only if** the stored
leave-one-clip-out metrics satisfy every one of these:

- at least 2 clips and at least 1 prediction were scored;
- the heuristic version, window, stride and confidence threshold recorded in the
  checkpoint match the running configuration;
- and `0 ≤ heuristic accuracy < hybrid accuracy ≤ 1` — the hybrid must actually
  beat the heuristic.

On the current data it does not:

| | Heuristic v2 | GRU | Hybrid (heuristic + GRU ≥ 0.6) |
|---|---:|---:|---:|
| LOCO accuracy, 436 predictions | **90.6 %** | 59.4 % | 82.6 % |

So the gate keeps the GRU out and sessions run the heuristic alone. The GRU fails
specifically on looking away (8 %), talking (6 %) and reading (31 %): with eight
clips it has seen too few examples of each. The fix is data, not architecture —
the plan calls for at least two hours of labelled sessions, collected with
`scripts/collect_training_data.py`.

This is deliberate design, not a workaround. A model that cannot demonstrate it is
better than the rules it would replace does not get deployed, and the test for
that is leave-one-clip-out so a model never scores a clip it trained on.

### If and when the GRU wins

`HybridActivityClassifier` then arbitrates per prediction:

1. Run the heuristic.
2. If it said `absent` or `multiple_people`, stop — counting facts are final.
3. Otherwise run the GRU. If it is at least
   `ACTIVITY_CONFIDENCE_THRESHOLD` (0.6) confident, and it is not claiming
   `absent` or `multiple_people`, its label wins.
4. If the winning label differs from the previous one but is below the threshold,
   hold the previous label instead of flipping on a weak signal.

## Training and evaluation

```bash
# Cache perception output for a labelled clip
uv run python scripts/collect_training_data.py \
    --from-video data/sample_videos/phone.mp4 \
    --labels data/sample_videos/labels.csv --out data/training/clips

# Train: per-clip holdout checkpoints plus the full model and its LOCO metrics
uv run python scripts/train_activity_model.py --clips

# Compare heuristic, GRU, hybrid and the deployed classifier, per clip
uv run python scripts/evaluate_activity_model.py --clips --profile exam_strict --out eval.md
```

`backend/activity/clips.py` replays a cached clip at the live classifier's
cadence, so an offline score is directly comparable to a live one. It refuses
truncated caches, and it refuses a checkpoint that does not hold out the clip it
is being asked to score. Overlapping labels in `labels.csv` count as correct for
either label, and unlabelled gaps are not scored.

## Measured accuracy

Per clip, leave-one-clip-out where a model is involved
(`docs/plan/reports/B2-intelligence-quality.md`):

| Clip | Accuracy |
|---|---:|
| `focused.mp4` | 100 % (95/95) |
| `second_person.mp4` | 100 % (54/54) |
| `absent.mp4` | 98 % (44/45) |
| `look_away.mp4` | 95 % (60/63) |
| `book.mp4` | 94 % (48/51) |
| `phone.mp4` | 92 % (46/50) |
| `talking.mp4` | 88 % (30/34) |
| `idle.mp4` | 41 % (18/44) |
| **Overall** | **90.6 % (395/436)** |

`idle.mp4` is the honest failure. Twelve of its 26 errors are a reaching sequence
where the subject reaches for objects below the camera's view — `reaching` was
never true there, because the wrists are clamped to the frame edge. Six more are
sitting still in front of the screen, which looks exactly like working. The rest
are label transitions and four frames where perception had no phone evidence at
all. Thresholds were not tuned further to fit one improvised clip.

### With label smoothing

The table above scores the rules alone. The deployed classifier wraps them in
`DwellSmoother` (`backend/activity/smoothing.py`), which shows a new label only after
2.5 s of agreement. Measured on 2026-12-15 with the current rules and libraries:

| | Accuracy | Label switches |
|---|---:|---:|
| Rules alone | 90.8 % (396/436) | 52 |
| Deployed, with smoothing | 83.7 % (365/436) | 21 |

Smoothing turns 45 predictions wrong and 14 right. Of the 45, 42 fall within 6 seconds
of a labelled change, which is the delay it adds on purpose. The rest are on `idle.mp4`.
`scripts/evaluate_pipeline.py` reports the deployed figure.

The rules' thresholds were developed on these same eight clips, so neither number
predicts accuracy for a new room, camera or person.
