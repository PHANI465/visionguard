# Stream B2 report: intelligence quality on real clips

**Status:** done on `feat/intelligence`. Codex built the clip replay, heuristic v2, LOCO training and model gate, the deviation cap, and the two new profiles. Codex hit its usage limit, so the lead finished the stream:

* merged A2 into the branch and rebuilt the clip cache;
* added the sustained-phone rule;
* fixed the `absent` rules and re-tuned `phone_detected`;
* retrained the LOCO checkpoints;
* ran acceptance and wrote this report.

One target is missed: `idle.mp4`. See "Deviations".

## Results (lead runs, 8 clips, `exam_strict`)

| Clip | W1 | After A2, W1 classifier | **B2** | Target | Met? |
|---|---:|---:|---:|---:|---|
| absent.mp4 | (new clip) | 96% | **98%** (44/45) | ≥ 70% | yes |
| book.mp4 | 37% | 73% | **94%** (48/51) | ≥ 70% | yes |
| focused.mp4 | 96% | 96% | **100%** (95/95) | ≥ 70% | yes |
| idle.mp4 | 23% | 23% | **41%** (18/44) | ≥ 55% | **no** |
| look_away.mp4 | 29% | 95% | **95%** (60/63) | ≥ 70% | yes |
| phone.mp4 | 66% | 78% | **92%** (46/50) | ≥ 70% | yes |
| second_person.mp4 | 93% | 93% | **100%** (54/54) | ≥ 70% | yes |
| talking.mp4 | 74% | 76% | **88%** (30/34) | ≥ 70% | yes |
| **Overall** | 62.9% | 81.7% | **90.6%** (395/436) | ≥ 85% | yes |

The B2 column comes from the raw-video evaluator `scripts/evaluate_pipeline.py --profile exam_strict`. That run used the profile before the final `absent` change, which only affects alerts, not activity labels. The cache evaluator `scripts/evaluate_activity_model.py --clips` gives identical per-clip numbers (0 points apart; the brief allows ±2) before and after that change.

| Alert check | Before (after A2, W1 scorer) | **B2** | Target | Met? |
|---|---|---|---|---|
| Max level during focused_work | focused.mp4 **high** (hand on chin, `flags: []`); phone.mp4 medium | **none or low on every clip** | none/low | yes |
| phone.mp4 high after the phone appears at 27 s | medium only | **high at 29.6 s** (2.6 s) | ≤ 3 s | yes |
| second_person.mp4 ≥ medium near 24 s | — | **medium at 25.2 s** | ≤ 26 s | yes |
| look_away.mp4 event in the sustained span | — | low 9.0 s, **medium 19.0 s** (`looking_away_long`), medium 38.8 s | an event | yes |
| absent.mp4 `absent` event | medium at 19.9 s (face lost, subject still seated) | **low 22.1 s, medium 22.5 s** | ≤ 23 s (16 + 5 + 2) | yes |
| absent.mp4 back to focused_work by 39 s (37 s + 2 s) | — | focused from 34.7 s | yes | yes |

## Model choice: heuristic stays deployed

The GRU was retrained with leave-one-clip-out (LOCO) on the rebuilt cache (`train_activity_model.py --clips`, real clips + synthetic, 50 epochs). Each clip is scored by a checkpoint that never saw it.

| | Heuristic v2 | GRU | Hybrid (heuristic + GRU ≥ 0.6) |
|---|---:|---:|---:|
| LOCO accuracy, 436 predictions | **90.6%** | 59.4% | 82.6% |

`build_classifier` loads `models/activity_gru_loco.pt` and uses the hybrid only if its stored LOCO metrics match the current heuristic version, window, stride and confidence threshold, *and* the hybrid's accuracy beats the heuristic's. Here it does not, so sessions run the heuristic alone. The GRU fails on look_away (8%), talking (6%) and book (31%): with 8 clips it has seen too few examples of each activity. This needs the ≥ 2 h of collected recordings the plan calls for.

## What changed and why

**Activity (`backend/activity/heuristic.py`, heuristic-v2)**

1. Evidence window of 1.25 s, with a release margin when a label is held. Transitions land within 2 s at every stride phase (tested), and labels don't flicker.
2. Looking away combines head yaw/pitch magnitudes, a profile test (nose outside the ears, with one ear clearly deeper), and `gaze_off_screen`. Gaze-off only counts when the person is not reading or writing, because looking down at a page is not looking away.
3. Writing needs desk-level wrists or wrist motion with the head down. Reading needs a book, or a steady head-down posture with both hands near the same page.
4. *(lead)* **Sustained phone.** A phone visible on ≥ 80% of the evidence window is `phone_use`, even when no hand can be linked to it. The hands are usually below the frame (see limitations), so the hand link often cannot be observed. Below that fraction, a phone still needs a hand or face link, so brief detections don't relabel focused work.

**Alerts**

5. `backend/anomaly/scorer.py`: the Ledoit–Wolf deviation alone is capped at the midpoint of the low band (`ScoringThresholds.deviation_low_band_fraction = 0.5`). Medium or high needs rule evidence. This removes the `flags: []` HIGH on focused.mp4. No contract change was needed.
6. Profile changes (every changed value):

| Profile | Rule | Before → after | Why |
|---|---|---|---|
| exam_strict | `phone_detected` min duration | 0.5 s → **2.0 s** | A2's CLIP stage reads a shirt logo as a phone for ~1.5 s in phone.mp4 (18–23 s). At 0.5 s that raised **high** during focused work at 20 s. A real phone stays in view well over 2 s, and the 27 s phone still reaches high in 2.6 s. |
| exam_strict | `phone_detected` severity | 0.8 → **0.85** | The EMA (α = 0.4) only approaches a lone rule's severity from below, so a 0.8 rule never quite reaches the `high` threshold of 0.8. At 0.85, a visible phone reaches high. |
| exam_strict | `looking_away`, `looking_away_long` signal | `gaze_off_screen == true` → **`activity == looking_away`** | The activity label adds head pose and the profile test, and leaves out reading/writing posture (Codex's change; kept). |
| exam_strict, workspace_balanced, self_track | `absent` signal | `face_present == false` → **`activity == absent`** | "No face for 5 s" is not absence. It fired whenever a seated person turned away: talking.mp4 8.2 s and 28.6 s (next to `second_person`), book.mp4 52.6 s, idle.mp4 28 s. The activity label is absent only when fusion sees no person (no YOLO person, face or pose). The new profiles already used it. |

Durations, cooldowns, thresholds and EMA α were otherwise reviewed on the clips and left alone. workspace_balanced and self_track only fire after minutes, and nothing on the clips argued for changing them.

7. New profiles:
   * `security_strict`: second person / second face / unauthorized device → high in 0.4 s; absence after 5 s; no gaze rules; no baseline.
   * `call_center`: no talking or phone-near-face rules; flags absence > 2 min, multiple people > 3 s, idle > 2 min, and eyes closed > 20 s.
   * The profile tests load all five built-ins and run a synthetic stream through each.

**Evaluation and training tooling**

8. `backend/activity/clips.py` replays cached perception at the live classifier cadence and scores against `labels.csv`. Overlapping labels count as correct for either label, and gaps stay unscored. `evaluate_activity_model.py --clips` compares heuristic, GRU, hybrid and deployed per clip. It refuses truncated caches and checkpoints that don't hold out the clip they score.
9. `train_activity_model.py --clips` writes per-clip holdout checkpoints (`activity_gru_loco.loco/`) and the full model with its LOCO metrics.

## Deviations from the brief

* **idle.mp4 is 41%, below its 55% bar.** I stopped rather than fit rules to one improvised clip. The 26 wrong predictions break down as:
  * **12, reaching (40–52 s)** → predicted writing, looking_away or focused. The subject reaches for things below the camera's view. In this head-and-shoulders framing the pose backend clamps off-frame landmarks to the frame edge, so both wrists sit at y = 1.0 in 80–97% of frames on most clips. Reaching cannot be seen; `reaching` was never true on this span.
  * **4, phone 17.8–20.8 s**: perception has no phone evidence on these frames (A2's 64% recall on idle.mp4).
  * **6, idle 3–6 s and stretching 52–55 s** → focused. Sitting still in front of the screen looks the same as working. Stretching (arms overhead) could become its own rule, but it would come from one clip.
  * **4, transitions**: the phone onset at 6.8 s, two one-frame phone gaps (10.8, 11.8 s), and the boundary at 39.8 s.
* `phone.mp4` shows `phone_use` for one prediction at 19.8 s from the shirt-logo false positive. The activity label flips, but no alert reaches medium.
* Lead-owned paths were not touched. No contract requests.

## Known limitations

* Hand-based activities (reaching, part of writing and reading) depend on hands being in frame. A webcam that frames only head and shoulders cannot separate them. Either the deployment guidance asks for a wider framing, or a later contract adds landmark visibility to the feature vector so the classifier can tell "hands unseen" from "hands at the edge".
* Absence alerts now follow the activity label. The session runner classifies every stride (1 s), so they arrive one prediction later than a raw-signal rule would.
* The GRU needs more real data; the gate keeps it out until it wins on LOCO.

## Tests

`uv run pytest -m "not camera"` (real models included) ran 181 tests. Two failed, both because of the lead's `phone_detected` change, and both expectations were updated:
* the exam_strict profile stream now shows the phone for 4 s instead of 2 s;
* in the golden three-minute replay, `phone_in_hand` alone carries the alert to high.

After the update, both files pass (33 tests). ruff, ruff format, `mypy backend scripts` and `mypy tests` are clean. Codex's profile test had a mypy error, which the lead fixed.

| Package | Statements | Coverage | Required |
|---|---:|---:|---:|
| activity | 347 of 357 | 97.2% | 90% |
| anomaly | 178 of 183 | 97.3% | 90% |
| pipeline | 251 of 262 | 95.8% | 85% |
| `backend/` total | | 98% | |

New lead tests:
* `test_sustained_phone_without_hand_link`: 7 of 7 window frames → phone_use; 4 of 7 → focused_work.
* The real-clip regressions in `tests/test_activity/test_clip_quality.py` (`-m models`): no medium or high alert during focused work on any clip, desk activities, sustained look-away, phone response, and presence transitions.

## How to run

```powershell
uv run python scripts/collect_training_data.py --from-video data/sample_videos/<clip>.mp4 --labels data/sample_videos/labels.csv --out data/training/clips
uv run python scripts/evaluate_activity_model.py --clips --profile exam_strict --out eval.md
uv run python scripts/train_activity_model.py --clips          # LOCO checkpoints + gate metrics
uv run python scripts/evaluate_pipeline.py --profile exam_strict
```
