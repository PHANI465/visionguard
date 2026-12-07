# P3 gesture model

**Status: trained and deployed (2026-12-06).** A small MLP replaces the joint-angle rules for the hand gesture whenever `models/hand_gestures.npz` exists.

## Data

HaGRIDv2 ([hukenovs/hagrid](https://github.com/hukenovs/hagrid), CC BY-SA 4.0 variant, see its license PDF). Only the annotations are used (720 MB zip). They include MediaPipe hand landmarks for every hand, so no images were downloaded. That also makes the training input the same kind of landmarks the live hand landmarker produces.

* 1,372,287 hands across 31 classes: HaGRIDv2's 33 gestures and `no_gesture`, with the three upside-down variants merged into their upright classes.
* HaGRID's own train / val / test splits, which are disjoint by subject: 983,991 / 154,981 / 233,315 hands.
* `no_gesture` (185k hands) is the natural-hand class: relaxed hands, hands holding nothing in particular. It is the main source of negatives for "this hand is not making a sign".

## Model

* Features (`backend/hands/learned.py`, shared by training and live inference). These use the 2D landmarks in pixel proportions, with the wrist at the origin, the wrist→middle-knuckle axis pointing up, and the palm length as the unit. On top of the 40 coordinates come 15 joint angles, 4 thumb-to-fingertip gaps and 3 gaps between neighbouring fingertips, 62 features in all. These features ignore position, size and in-plane rotation.
* MLP 62 → 256 → 128 → 31 (ReLU, dropout 0.1), AdamW, cosine schedule, batch 2048. Training stops early on validation accuracy; it ran 16 epochs in about 10 minutes on CPU.
* Augmentation: random mirroring (left and right hands), landmark noise (1.5% of the palm length), and ±15% horizontal stretch. HaGRID gives no image size, so the source aspect was estimated at 0.94 from bone-length symmetry, and the stretch covers the error.
* Inference averages the hand and its mirror image, in numpy with no torch at runtime. A softmax temperature of 1.09 is fitted on validation. Confidence thresholds: 0.6 in general, 0.8 for the middle finger, because a rude gesture is reported.

## Results (test subjects, 233,315 hands)

31-class accuracy is **94.4%**. On the eight gestures VisionGuard uses, accuracy is **99.0%**. The comparison columns are the old rules applied to a 20,000-hand sample of the same 2D landmarks. They are indicative only: live, the rules use 3D world landmarks, which HaGRID does not have.

| Gesture | Precision | Recall | Test hands | Rules precision | Rules recall |
|---|---:|---:|---:|---:|---:|
| open_palm | 0.991 | 0.993 | 24,556 | 0.45 | 1.00 |
| fist | 0.989 | 0.974 | 4,877 | 0.30 | 0.70 |
| point | 0.966 | 0.939 | 9,526 | 0.18 | 0.57 |
| peace | 0.995 | 0.989 | 24,699 | 0.67 | 0.98 |
| thumb | 0.983 | 0.976 | 9,872 | 0.38 | 0.71 |
| middle_finger | 0.995 | 0.968 | 4,845 | 0.98 | 0.91 |
| pinch | 0.994 | 0.996 | 4,989 | 0.21 | 0.75 |
| other | 0.991 | 0.995 | 149,951 | 0.95 | 0.38 |

The weakest fine classes are two-handed: `thumb_index2` (57% recall) and `timeout` (70%). They get confused with their one-handed counterparts because the model sees one hand at a time. All of them map to `other`, so they do not affect the signals.

**On the sample clips**, where nobody makes a deliberate gesture, the model labels almost every hand `other`: 72 of 72 on second_person and 43 of 43 on phone. The rules called 33 of the phone.mp4 hands "thumb", plus fists and pinches elsewhere. Neither the model nor the rules produced a middle finger on any clip.

## Run

```
curl -L -o data/external/hagrid/annotations.zip https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip
uv run python scripts/train_gestures.py   # → models/hand_gestures.npz + .json (metrics)
```

Set `HAND_GESTURE_MODEL=false` to fall back to the rules.

## Limits

* HaGRID shows people presenting gestures to a camera from 0.5 to 4 m. Exam hands that write, type or hold things are covered by `no_gesture`, but not as fully as a recorded exam session would cover them. Labelled sessions should be added to training when they exist.
* The fine class names, such as `call`, are not exposed yet. Only the mapped `HandGesture` value reaches the signals and the overlay.
