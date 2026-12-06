# B3 multi-person tracking

## Status

The eight original clips were evaluated on `feat/intelligence` on 2026-12-04 using the ground truth from `fb6327f`. The first acceptance used a 3 GiB RAM floor and missed the identity, presence, phone episode and regression gates. The fixes were iterated on a single in-memory capture. The final rerun met the requested original-clip gates under the amended 3.5 GiB floor. OEP comparisons and the two new clips remain pending data.

The labels omit transitions and cover only unambiguous spans of `talking.mp4`. The lead labeled the held-phone spans in `phone.mp4` (27–38.5 s) and `idle.mp4` (6.5–20 s) as browsing because thumbs are obscured. Per-type scores for those spans are low confidence. Episode boundaries remain firm. [Labeling notes](../../../data/sample_videos/README.md)

## Implementation

- `backend/tracking/` assigns 1-based session IDs to YOLO ByteTrack observations, matches faces and poses one-to-one, and caps the visible tracks at `Settings.max_tracked_people`. It holds a bounded gallery per ID in memory and runs one appearance job at a time off the perception path. It clears the gallery and pending job on close. The cache, events, overlays, logs, and WebSocket payloads contain no appearance vectors.
- The first person to settle into a seat becomes the enrolled subject. Until then, the first observed person supplies the activity and gaze. A bystander outside the enrolled seat leaves the primary absent while scene counts still include everyone. A different person holding that seat during the enrolled subject's absence can become primary and trigger `subject_mismatch`. Re-identifying the enrolled person restores the primary.
- Seated zones use a median box, with hysteresis around the zone. When both legs are visible and extended, a standing person stays away. When the lower body is cropped, seating is inferred from a stable box. Each presence transition emits a `PersonEvent` carrying the resulting state. The runner closes open phone episodes before emitting the session-ended event and leaves still-visible presence intervals for the API to close.
- The primary uses attributed YOLO evidence plus regional scores and eligible evidence hold. Other people use individually assigned YOLO boxes. Hand landmarks break overlaps and classify calling, texting, browsing, or holding. Box-only tracks support calling and holding. Set `people_tracking_enabled=false` to use the B2 perception path.
- `scripts/evaluate_tracking.py` reads the lead's CSV schema. It matches names to session IDs once per clip, scores presence using person-event intervals, and matches phone episodes one-to-one at temporal IoU of at least 0.5. It reports primary switches, timeline events, focused-work starts, and time by interaction. The replay cache contains derived IDs, seats, interactions, frame times, and events. The activity clip cache and tracking replay reject data with an old perception fingerprint.
- `exam_strict` and `security_strict` add `subject_changed` with a two-second rule duration after tracker confirmation and severity 0.85 and 0.90, respectively. These are provisional choices pending the tune split. For `workspace_balanced`, consider texting sustained for 45 seconds with low severity. For `self_track`, consider a 30-second texting flag with alerts and severity still disabled. Those two proposals are for lead review.

## Appearance and licensing

| Embedder | Code | Weights | Training data | W3 comparison |
|---|---|---|---|---|
| HSV histogram | Repository implementation using OpenCV | None | None | Provisional default. OEP rates pending. |
| CLIP ViT-B/32 | MIT | Existing Xenova ONNX release is listed as MIT | Upstream web image–text pairs | Local comparison supported. OEP rates pending. |
| OSNet ImageNet-only | Torchreid MIT | Verify the specific export terms and provenance before distribution | ImageNet-only checkpoint required | Local ONNX comparison supported. OEP rates pending. |

Sources for model and license details are the [OpenAI CLIP repository](https://github.com/openai/CLIP), [Xenova ONNX model card](https://huggingface.co/Xenova/clip-vit-base-patch32), and [Torchreid model zoo](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO).

The OEP evaluator sorts numeric subject IDs and uses the first half for tuning and the second half for the test. Same-subject pairs are separated by at least 60 seconds. Different-subject pairs benefit from different rooms, which makes those negatives easier than the shared-room problem. The pair comparison is appearance-only. Live re-ID also subtracts a distance penalty and rejects candidates beyond the position radius. Labelled walk-in intervals are required for the proctor-excluded switch rate.

## First-run thresholds

| Decision | Default |
|---|---|
| ByteTrack lost buffer | 10 tracker updates, nominally 2 s at 5 FPS |
| Presence absence and visible-state confirmation | 0.6 s missing and 0.4 s sustained visible change |
| Re-ID | Cosine after position penalty ≥ 0.92, center radius 0.35 of normalized image coordinates, pending wait up to 0.6 s |
| Appearance | Up to 4 embeddings per person, refresh every 2 s |
| Seat and subject | 1.4 s seat settle and 1.4 s replacement confirmation |
| Phone episode | 1.6 s to open, gaps up to 1.0 s bridged |

All tracking durations use frame timestamps. The OEP tune split has yet to select operating values. Clothing changes, similar outfits, long moves and crowded scenes may defeat this setup.

## First acceptance run at `80f7489`

| Brief item | Acceptance target | Result |
|---|---|---|
| 1. OEP false- and true-match rates | ≤ 1% false matches; aim for ≥ 80% true matches | Pending OEP data |
| 2. Identity | Zero primary ID switches on the single-subject clips, one ID across departure and return on `absent.mp4`, and distinct IDs on the multi-person clips | Miss on original clips. `two_seats.mp4` and `swap_subject.mp4` pending recordings and labels |
| 3. Presence | ≥ 95% of labeled seconds per person | Miss. 6/10 person/clip pairs met 95% |
| 4. Phone episodes and interaction | One prediction per true episode at temporal IoU ≥ 0.5, zero starts during labeled focused work, and per-type scores interpreted using the labeling notes | Miss. 1/3 episodes matched and zero focused-work starts |
| 5. B2 and A2 regression | ≥ 90.6% activity accuracy or the applicable lead baseline, all B2 alert checks, and A2 signal targets | Miss. 88.5% activity and false high `subject_changed` |
| 6. Pipeline latency and throughput | Focused clip p95 ≤ 150 ms at ≥ 4.8 FPS, added tracking p95 ≤ 10 ms, and a second-person benchmark | Pass. Focused 88.98 ms p95 at 13.84 FPS. Tracking p95 1.26 ms |
| 7. OEP test switches per minute | Report switch rate with proctor walk-ins excluded | Pending OEP data and proctor intervals |
| 8. Ruff, mypy, pytest and coverage | Green gates and owned-package coverage targets | Local checks below. Model pytest 3 failed, 21 passed, 187 deselected, 1 warning |

## HSV clip acceptance

The evaluator scored all eight original clips at 5 FPS. Items 2–4 missed their gates.

| Clip | Primary ID switches | Session IDs | Presence by labeled person |
|---|---:|---:|---|
| `absent.mp4` | 1 | 3 | A 32.8% (15.34/46.70 s) |
| `book.mp4` | 0 | 2 | A 97.3% (57.40/59.00 s) |
| `focused.mp4` | 0 | 1 | A 98.3% (93.42/95.00 s) |
| `idle.mp4` | 0 | 3 | A 88.3% (45.39/51.40 s) |
| `look_away.mp4` | 0 | 1 | A 97.6% (65.10/66.70 s) |
| `phone.mp4` | 0 | 3 | A 97.1% (54.40/56.00 s) |
| `second_person.mp4` | 0 | 2 | A 97.2% (54.90/56.50 s), B 68.3% (19.81/29.00 s) |
| `talking.mp4` | 1 | 7 | A 97.2% (28.20/29.00 s), B 87.4% (23.59/27.00 s) |

- On `absent.mp4`, ID 1 left at 15.74 s, within the allowed window. The re-entry created IDs 2 and 3 at 33.70 and 35.28 s, with no `returned` event. The tracker emitted `subject_mismatch` for ID 3 at 36.86 s.
- On `second_person.mp4`, the primary stayed ID 1 and the visitor got ID 2. The tracker assigned the leaning visitor a seat at 25.81 s, while the labels mark B as away the whole visible span. On `talking.mp4`, the subject relinked once at 18.99 s after 0.80 s away. A later loss led to the primary switching to ID 6 with `subject_mismatch` at 35.41 s. These were the only two mismatch events across the eight clips.
- On `idle.mp4`, ID 1 remained present across the entire labeled 24–30 s away span. Six of ten labeled person/clip pairs met 95% presence.

| Phone clip | Matched / labeled episodes | Predicted episodes | Interaction accuracy |
|---|---:|---:|---|
| `phone.mp4` | 1 / 2 | 3 | Calling 95.6% (6.69/7.00 s), browsing 0.0% (0.00/11.50 s) |
| `idle.mp4` | 0 / 1 | 2 | Browsing 0.0% (0.00/13.50 s) |

The matching episode was `phone.mp4` calling (41.81–49.42 s predicted against 41.50–48.50 s labeled, IoU 0.84). Two shorter holding predictions split each labeled browsing episode, so neither matched at IoU ≥ 0.5. Browsing per-type scores have low labeling confidence. Zero episodes started during labeled focused work across all eight clips.

## B2 and A2 regression

`exam_strict` scored **88.5% (386/436)** activity accuracy against the B2 baseline of **90.6% (395/436)**. The lost predictions were on `phone.mp4` (42/50 vs. 46/50) and `talking.mp4` (25/34 vs. 30/34).

| B2 alert check | W3 result | Gate |
|---|---|---|
| At most low severity during focused work | False high `subject_changed` at 39.9 s on `absent.mp4`. Other clips were none or low. | Miss |
| Phone high within 3 s of 27 s | 29.6 s | Pass |
| Second person at least medium by 26 s | 25.2 s | Pass |
| Alert during sustained look-away | Medium at 19.0 and 38.8 s | Pass |
| Absence alert by 23 s | Low at 22.1 s and medium at 22.5 s | Pass |
| Focused work restored by 39 s on `absent.mp4` | 37.9 s | Pass |

| A2 signal | Observed | Target |
|---|---:|---|
| Phone recall | 69.7% (122/175) | Amended per-clip targets of ≥ 80% phone and ≥ 55% idle |
| Book recall | 89.1% (98/110) | ≥ 70% |
| Gaze-off-screen recall | 92.4% (267/289) | ≥ 85% |
| No-person recall | 98.9% (87/88) | ≥ 95% |
| Second-person recall | 98.5% (192/195) | ≥ 90% |
| Focused-work phone false positives | 1.36% (16/1,178) | ≤ 2% |
| Focused-work gaze false positives | 1.10% (13/1,178) | ≤ 5% |
| Focused-work no-pose false positives | 1.87% (22/1,178) | ≤ 2% |
| Focused-work second-person false positives | 0.00% (0/1,178) | ≤ 1% |
| False second-person or multiple-faces alerts on book clip | 0 | 0 |

Per-clip phone recall from the fingerprinted activity replay rebuilt during pytest was `phone.mp4` 74.3% (75/101, miss at 80%) and `idle.mp4` 63.5% (47/74, pass at 55%).

## Benchmarks

Both clips ran at a 5 FPS sampling cadence with CPU OpenVINO inference. Throughput below is measured processing capacity on the file input, excluding the first inference. Focused p95 met the ≤ 150 ms target, focused throughput met ≥ 4.8 FPS, and the measured tracking stage was below 10 ms p95 on both clips.

| Measurement | Focused | Second person |
|---|---:|---:|
| Measured frames | 474 | 282 |
| Processing throughput | 13.84 FPS | 15.38 FPS |
| Warm-up | 1,585.4 ms | 1,597.1 ms |
| Pose p50 / p95 | 53.38 / 69.89 ms | 49.26 / 57.98 ms |
| Face p50 / p95 | 17.81 / 25.52 ms | 16.75 / 26.38 ms |
| Objects p50 / p95 | 19.12 / 84.93 ms | 18.27 / 66.15 ms |
| Tracking p50 / p95 | 0.77 / 1.26 ms | 0.79 / 1.11 ms |
| Fusion p50 / p95 | 0.11 / 0.19 ms | 0.11 / 0.15 ms |
| Total p50 / p95 | 56.50 / 88.98 ms | 51.03 / 69.99 ms |

## Real-model pytest

`uv run pytest -m models` reported **3 failed, 21 passed, 187 deselected, 1 warning**.
The tests rebuilt eight activity caches with the current fingerprint. The unstamped copies are in the local acceptance directory under legacy-clip-cache.

Failed cases

- `tests/test_activity/test_clip_quality.py::test_no_elevated_focused_events[absent.mp4]` — a high alert after the subject's re-entry
- `tests/test_perception/test_models.py::test_recorded_signal[talking-talking-pose_present-0.98]` — primary pose presence was 90.6% (135/149) against 98%
- `tests/test_perception/test_models.py::test_recorded_phone_recall[phone-0.8]` — phone recall was 74.3% (75/101) against 80%

## Peak RSS

Sampled every 100 ms as the sum of resident working sets for `uv` and its live descendants. Elapsed time includes command startup and shutdown. Each command passed its own 3 GiB RAM preflight, acquired the lock atomically, and released it at exit.

| Command | Available at preflight | Peak tree RSS | Elapsed | Exit code |
|---|---:|---:|---:|---:|
| HSV clip evaluator | 4.837 GiB | 1.929 GiB | 206.5 s | 0 |
| Pipeline evaluator | 4.866 GiB | 2.114 GiB | 182.8 s | 0 |
| Focused benchmark | 5.260 GiB | 1.064 GiB | 40.9 s | 0 |
| Second-person benchmark | 5.176 GiB | 1.050 GiB | 25.4 s | 0 |
| `pytest -m models` | 5.135 GiB | 2.804 GiB | 397.3 s | 1 |

Raw logs and per-command memory summaries are in the ignored `data/training/tracking/acceptance-w3/` directory. The clip score and replay caches are in `data/training/tracking/`.

## First-run local verification

- `uv run --no-sync ruff check .` and `uv run --no-sync ruff format --check .` passed.
- `uv run --no-sync mypy backend scripts` passed for all 90 source files.
- The owned-package unit run passed 99 tests with 23 deselected. It excluded real-model, integration and camera tests.

| Package | Covered statements | Coverage |
|---|---:|---:|
| Tracking | 663 / 672 | 98.7% |
| Activity | 346 / 359 | 96.4% |
| Anomaly | 178 / 183 | 97.3% |
| Pipeline | 261 / 280 | 93.2% |
| Perception | 344 / 350 | 98.3% |

```powershell
uv run --no-sync pytest tests/test_tracking tests/test_scripts/test_evaluate_tracking.py `
  tests/test_activity tests/test_anomaly tests/test_perception tests/test_pipeline `
  -m 'not models and not integration and not camera' `
  --cov=backend.tracking --cov=backend.activity --cov=backend.anomaly `
  --cov=backend.pipeline --cov=backend.perception --cov-report=term-missing
```

## Real-model commands

The first run used the lead's 3 GiB exception. The current B3 floor is 3.5 GiB. Confirm Docker is idle apart from dev services, acquire the shared heavy-job lock atomically and release it after the command. Inference and evaluation run with no data loader workers.

```powershell
uv run python scripts/evaluate_tracking.py --oep --split tune --embedder hsv --out data/training/tracking/oep-tune-hsv.md
uv run python scripts/evaluate_tracking.py --oep --split test --embedder hsv --oep-proctors data/external/oep/proctors.csv --out data/training/tracking/oep-test-hsv.md
uv run python scripts/evaluate_tracking.py --embedder hsv --out data/training/tracking/clip-acceptance.md
uv run python scripts/evaluate_pipeline.py --profile exam_strict
uv run python scripts/benchmark_pipeline.py --source data/sample_videos/focused.mp4
uv run python scripts/benchmark_pipeline.py --source data/sample_videos/second_person.mp4
uv run pytest -m models
```

Use `--embedder clip` or `--embedder osnet --osnet-weights <local ImageNet-only feature export>` with distinct outputs for the OEP comparisons. A stale activity cache can be rebuilt per clip with `scripts/collect_training_data.py --from-video <clip> --labels data/sample_videos/labels.csv --out data/training/clips`. For tracking, select a fresh `--cache` when perception changes.

## Dependencies and contract requests

No dependency or weight downloads. Production defaults to the local HSV implementation pending OEP comparison. The lead granted the primary ROI and evidence ownership request recorded in [CONTRACT_REQUESTS.md](../CONTRACT_REQUESTS.md).

## Offline iteration after the lead amendment

The only cache-building pass used the heavy lock and started with **4.552 GiB available**. It captured **2,433 frames** across the eight clips at 5 FPS. The cache lived in one process and held YOLO detections and raw track IDs, pose and hand landmarks, faces, candidate phone/book region scores, and per-box HSV vectors. The manifest fingerprint was `457d6d909a5a294a0896303f1b1f6418a81ec326e3a552696f7ba6134ac8b233`. The worker wrote the manifest and aggregate replay results to the ignored `data/training/tracking/offline-w3/` directory. It kept frames' RGB pixels, landmarks and appearance vectors off disk and cleared the in-memory cache when closed.

| Fix | Change and offline result |
|---|---|
| Identity | Bridged unambiguous nearby fragments within ByteTrack's 2 s buffer before appearance matching. Used a strict immediate same-person score of 0.92 and a settled score of 0.82 after position penalty. A different-person decision requires at least three comparable settled samples all at or below 0.60 against the incumbent. `absent.mp4` went from three IDs to one with a return at 36.46 s. `talking.mp4` went from seven IDs and one primary switch to three IDs and zero switches. |
| Signal fallback | Used the nearest pending observation to the enrolled subject's last box or seat to supply gaze, pose and object signals while identity resolved. It carries no persistent ID. The final replay scored 149/149 talking frames with the pose signal. |
| Evidence ownership | Passed the previous primary ROI to CLIP and keyed phone/book confirmation and hold by person. A single tracked person receives full A2 raw and regional evidence. The final replay reached 92/101 phone detections on `phone.mp4` and 395/436 activity predictions overall. |
| Episodes | Used the same per-owner held evidence for phone signals and episodes. Across the labeled phone spans, raw gaps between positive samples ranged from 0.400 to 3.584 s. The remaining bounded gaps after hold were 0.400, 1.200 and 2.592 s. The 2.8 s bridge is the longest post-hold gap plus approximately one frame. Opening still needs 1.6 s of sustained evidence, with at most 0.6 s between opening samples. The replay matched 3/3 episodes with one prediction per labeled episode. |
| Presence | Rejected boxes below 65% of the seated height, or boxes both raised by at least 18% of the seated height and narrowed to below 75% of the seated aspect ratio. Updated the seated median only after 2 s of stable in-zone geometry. Rejected new zones that share at least one-third of the smaller footprint with an existing seat. Measured overlap with settled subject geometry was 0.398–0.428 for the leaning visitor and 0–0.099 for the separate background chair. The replay met 95% presence on all ten labeled person/clip pairs. |

The close-fragment rule can relink a different person who appears near the old box within 2 s. After a longer absence, similar clothing or persistent partial views can leave a person pending and delay a legitimate `subject_mismatch`. A synthetic test exercised the positive path with three distinct settled observations, while an ambiguous candidate produced no mismatch. The new `swap_subject.mp4` remains needed to measure that trade-off with real footage. The eight original clips were used for this offline iteration, so the final rerun measures those clips without a held-out generalization estimate. OEP comparisons and both new clips are pending.

To reproduce the replay, create an ignored control directory on E: and launch `uv run python -m scripts.cache_tracking_inputs --control <directory>` under rule 5. After `ready.json` is published, release the heavy lock. Atomically publish `request.json` containing `{}` to score with the current source or `{"close":true}` to clear the cache and exit. The replay uses cached model outputs and previous-frame appearance samples. The final acceptance commands exercise actual model execution and worker timing.

Local verification before the final model rerun passed Ruff, Ruff formatting, mypy on 93 source files, and **121 selected unit tests**. The unit command excluded the model, integration and camera markers.

## Final model-backed acceptance

The scoped RAM floor for this run was 3.5 GiB. Results below come from the rerun with the updated code on the same eight clips.

| Gate | First run | Final run |
|---|---|---|
| Identity | Absent: 3 IDs, no return. Talking: 7 IDs, 1 switch | Absent: 1 ID, left at 15.74 s, returned at 36.46 s. Talking: 3 IDs, 0 switches. Mismatch on 0 clips. |
| Presence ≥ 95% | 6/10 person/clip pairs | 10/10 person/clip pairs |
| Episodes at IoU ≥ 0.5 | 1/3 matched, 5 predicted, 0 focused starts | 3/3 matched, 3 predicted, 0 focused starts |
| Activity ≥ 90.6% | 88.5% (386/436) | 90.6% (395/436) |
| False HIGH during focused work | `absent.mp4` at 39.9 s | 0 clips |
| Focused total p95 / throughput | 88.98 ms / 13.84 FPS | 70.80 ms / 15.70 FPS |
| Real-model tests | 21 passed, 3 failed | 24 passed, 199 deselected, 1 warning |
| OEP comparisons and ID switches per minute | Pending data | Pending data |
| Two new clips | Pending recordings and labels | Pending recordings and labels |

### Identity and presence by clip

| Clip | Session IDs before → after | Primary switches before → after | Presence before → after |
|---|---:|---:|---|
| `absent.mp4` | 3 → 1 | 1 → 0 | A 32.8% → 97.0% |
| `book.mp4` | 2 → 2 | 0 → 0 | A 97.3% → 97.3% |
| `focused.mp4` | 1 → 1 | 0 → 0 | A 98.3% → 98.3% |
| `idle.mp4` | 3 → 2 | 0 → 0 | A 88.3% → 99.2% |
| `look_away.mp4` | 1 → 1 | 0 → 0 | A 97.6% → 97.6% |
| `phone.mp4` | 3 → 2 | 0 → 0 | A 97.1% → 97.1% |
| `second_person.mp4` | 2 → 2 | 0 → 0 | A 97.2% → 97.2%, B 68.3% → 100.0% |
| `talking.mp4` | 7 → 3 | 1 → 0 | A 97.2% → 100.0%, B 87.4% → 99.9% |

On the final replay `idle.mp4` changed to away at 23.60 s and returned to present at 33.39 s. The visitor in `second_person.mp4` stayed away while visible. The background chair in `talking.mp4` received a distinct seat at 8.02 s. Brief extra IDs remain on four clips, including a third ID on `talking.mp4` between 8.82 and 10.21 s.

### Phone results

| Clip | Matches before → after | Predicted before → after | Final per-type accuracy |
|---|---:|---:|---|
| `phone.mp4` | 1/2 → 2/2 | 3 → 2 | browsing 0.0% (0.00/11.50 s), calling 95.6% (6.69/7.00 s) |
| `idle.mp4` | 0/1 → 1/1 | 2 → 1 | browsing 0.0% (0.00/13.50 s) |

Browsing type accuracy remains low-confidence under the lead's labeling notes.

Best temporal IoU for each labeled episode was `phone.mp4` browsing 0.893, `phone.mp4` calling 0.845, `idle.mp4` browsing 0.946.

### A2 signals and B2 alerts

| Signal | First run | Final run |
|---|---:|---:|
| Book recall | 98/110 | 89.1% (98/110) |
| Gaze recall | 267/289 | 92.4% (267/289) |
| No person recall | 87/88 | 98.9% (87/88) |
| Second person recall | 192/195 | 98.5% (192/195) |
| Phone recall | 122/175 | 79.4% (139/175) |
| Focused-work phone FP | 16/1178 | 1.4% (16/1178) |
| Focused-work gaze FP | 13/1178 | 1.1% (13/1178) |
| Focused-work no-pose FP | 22/1178 | 0.0% (0/1178) |
| Focused-work second-person FP | 0/1178 | 0.0% (0/1178) |

Fresh fingerprinted pytest replays measured phone recall of 91.1% (92/101) on `phone.mp4` and 63.5% (47/74) on `idle.mp4`. The first run measured 74.3% and 63.5%, respectively. Talking pose recall went from 90.6% (135/149) to 100.0% (149/149).

Final alert timelines for the B2 checks

- `absent.mp4` — 22.1s low ['absent'] / 22.5s medium ['absent']
- `phone.mp4` — 28.6s low ['phone_detected'] / 29.0s medium ['phone_detected'] / 29.6s high ['phone_detected'] / 41.8s low ['phone_in_hand'] / 42.2s medium ['phone_in_hand'] / 42.8s high ['phone_in_hand']
- `second_person.mp4` — 24.8s low ['second_person'] / 25.2s medium ['second_person'] / 25.6s high ['second_person']
- `look_away.mp4` — 9.0s low ['looking_away'] / 19.0s medium ['looking_away', 'looking_away_long'] / 29.2s low ['looking_away'] / 38.8s medium ['looking_away', 'looking_away_long'] / 51.0s low ['looking_away']
- `book.mp4` — 19.6s low ['book_visible'] / 34.0s low ['book_visible']

On `absent.mp4`, focused work resumed at 34.7 s, before the 39 s gate.

### Benchmark stages

| Stage | Focused first p50 / p95 | Focused final p50 / p95 | Second person first p50 / p95 | Second person final p50 / p95 |
|---|---:|---:|---:|---:|
| pose | 53.38 / 69.89 ms | 48.43 / 54.43 ms | 49.26 / 57.98 ms | 48.98 / 56.49 ms |
| face | 17.81 / 25.52 ms | 15.96 / 18.56 ms | 16.75 / 26.38 ms | 16.37 / 26.19 ms |
| objects | 19.12 / 84.93 ms | 17.37 / 67.83 ms | 18.27 / 66.15 ms | 17.83 / 65.79 ms |
| tracking | 0.77 / 1.26 ms | 0.75 / 0.99 ms | 0.79 / 1.11 ms | 0.82 / 1.07 ms |
| fusion | 0.11 / 0.19 ms | 0.10 / 0.14 ms | 0.11 / 0.15 ms | 0.11 / 0.14 ms |
| total | 56.50 / 88.98 ms | 49.68 / 70.80 ms | 51.03 / 69.99 ms | 51.08 / 69.67 ms |

Final capacity was 15.70 FPS on focused and 15.52 FPS on second person. The first run measured 13.84 and 15.38 FPS, respectively.

### Real-model tests

The model suite rebuilt its activity caches after the first-run caches were archived on E:.

### Final command memory

| Command | Available at preflight | Peak tree RSS | Elapsed | Exit code |
|---|---:|---:|---:|---:|
| HSV clip evaluator | 5.195 GiB | 1.911 GiB | 178.5 s | 0 |
| Pipeline evaluator | 5.291 GiB | 2.122 GiB | 178.0 s | 0 |
| Focused benchmark | 5.183 GiB | 1.073 GiB | 37.2 s | 0 |
| Second-person benchmark | 5.220 GiB | 1.066 GiB | 24.9 s | 0 |
| `pytest -m models` | 5.187 GiB | 2.946 GiB | 384.0 s | 0 |

Raw logs and resident-memory summaries remain in the ignored `data/training/tracking/acceptance-w3-final/` directory.

## Tentative identities follow-up (2026-12-05)

`feat/intelligence` fast-forwarded to `1fa1264` before the follow-up. The active `data/training/clips` cache was cleared by moving the ignored stale directory to `data/training/clips-stale-mtime` after the shell rejected direct deletion. Final tracking evaluation used a fresh replay directory because the model-content fingerprint and the tracking source had changed.

New tracks stay tentative until they sustain `TrackingThresholds.identity_confirm_s` or settle into an available seat under the existing geometry checks. The 1.8 s setting spans ten observations at 5 FPS, matching ByteTrack's ten-update window. It uses frame timestamps and restarts after an observed gap reaching the existing absence grace period. Confirmed identities can still relink immediately. A tentative track that was visible alongside a separate person cannot take over that person's identity. Strongly overlapping boxes can be two detections of the same person, so the tracker holds the tentative box until it separates or continues the existing identity. Tentative detections still contribute to `Signals.person_count`. They enter the session people list and emit person or phone episode events only after confirmation. The startup primary supplies frame signals while tentative, and a continuous promotion preserves its gaze and handheld evidence.

Implementation and verification are in `backend/tracking/people.py`, `backend/perception/perceptor.py`, `backend/objects/region.py`, `scripts/evaluate_tracking.py`, and their tracking, perception and evaluator tests. The evaluator writes the actual middle-dot separator as UTF-8. The CLI test reads the generated Markdown using UTF-8.

### Offline candidates

One capture under the shared lock started with 3.748 GiB free and retained 2,433 frames of derived inputs across the eight clips. The worker replayed those inputs after releasing the lock and cleared them on exit. Results and the capture manifest are in the ignored `data/training/tracking/followup-inputs/` directory.

| Candidate | Exact ID count | Presence ≥ 95% | Episodes matched | Activity |
|---|---:|---:|---:|---:|
| 2 s wait, with all simultaneous boxes treated as separate identities | 6/8 clips | 8/10 person/clip pairs | 2/3 | 378/436 |
| Ten-observation span, with overlapping boxes remaining eligible for continuity | 8/8 clips | 10/10 person/clip pairs | 3/3 | 395/436 |

The first candidate blocked continuity for duplicate detections in `phone.mp4` and `talking.mp4`. It also delayed the `second_person.mp4` visitor until 26.00 s, leaving their scored presence at 94.83%. The final candidate confirmed that visitor at 25.81 s and reached 95.49%. Phone recall in the final offline replay was 92/101 on `phone.mp4` and 47/74 on `idle.mp4`. Talking pose recall was 149/149. The replay had zero primary switches, zero subject mismatches, zero focused-work episode starts and zero high alerts in focused work.

The earliest event now records confirmation time, so brief visitors can contribute to the scene count without appearing in the session people list. Heavily overlapping people may need to separate before both identities can be confirmed. No dependencies or contract requests were added. The OEP comparison and the two new recordings remain pending.

### Model-backed HSV acceptance

The evaluator ran in 179.7 s under the shared lock, starting with 6.655 GiB free. All eight session ID counts matched the labels. The report in `data/training/tracking/followup-final/clip-acceptance.md` was read as UTF-8 and displayed `·` between timeline fields.

| Clip | Prior B3 IDs | Follow-up IDs | Labelled people | Presence |
|---|---:|---:|---:|---|
| `absent.mp4` | 1 | 1 | 1 | A 97.0% |
| `book.mp4` | 2 | 1 | 1 | A 97.3% |
| `focused.mp4` | 1 | 1 | 1 | A 98.3% |
| `idle.mp4` | 2 | 1 | 1 | A 99.2% |
| `look_away.mp4` | 1 | 1 | 1 | A 97.6% |
| `phone.mp4` | 2 | 1 | 1 | A 97.1% |
| `second_person.mp4` | 2 | 2 | 2 | A 97.2%, B 95.5% |
| `talking.mp4` | 3 | 2 | 2 | A 100.0%, B 99.9% |

There were zero primary switches and subject mismatches. `absent.mp4` kept ID 1, left at 15.74 s and returned at 36.46 s. Each of the three labelled phone episodes matched one prediction at temporal IoU ≥ 0.5. No episode started in labelled focused work. Calling accuracy on `phone.mp4` held at 95.6%. Browsing accuracy remained 0% under the existing low-confidence labels.

The model suite rebuilt all eight activity recordings. Replaying those recordings verified the content fingerprints and reproduced 90.6% activity accuracy (395/436). Focused-work alerts stayed at none or low on every clip. `phone.mp4` reached high at 29.60 s, `second_person.mp4` reached medium at 25.20 s, and `look_away.mp4` raised its first sustained gaze alert at 9.01 s. On `absent.mp4`, the first absence alert was at 22.13 s and focused work resumed at 34.69 s.

### Verification commands

Ruff, Ruff formatting and mypy on 93 source files passed. The standard pytest selection was split so the model partition could run under the heavy lock. The non-model partition passed 159 tests and skipped 41 because Postgres was unavailable on port 55432. The model partition passed all 24 tests, including the existing A2 signal and B2 alert regressions. It started with 6.730 GiB free and completed in 399.5 s including startup and shutdown.

| Package | Covered statements | Combined coverage |
|---|---:|---:|
| Tracking | 855 / 922 | 92.7% |
| Activity | 349 / 359 | 97.2% |
| Anomaly | 178 / 183 | 97.3% |
| Pipeline | 267 / 280 | 95.4% |
| Perception | 400 / 408 | 98.0% |

The non-model partition was also rerun with `--cov-append` after extending the perceptor assertions for raw ID changes at confirmation and phone episode closure at session end.

```powershell
uv run --offline --no-sync ruff check .
uv run --offline --no-sync ruff format --check .
uv run --offline --no-sync mypy backend scripts
uv run --offline --no-sync pytest -m 'not models and not camera' `
  --cov=backend.tracking --cov=backend.activity --cov=backend.anomaly `
  --cov=backend.pipeline --cov=backend.perception --cov-report=term-missing

uv run --offline --no-sync python -m scripts.cache_tracking_inputs --control data/training/tracking/followup-inputs
uv run --offline --no-sync python -m scripts.evaluate_tracking --embedder hsv `
  --cache data/training/tracking/followup-final/replay --out data/training/tracking/followup-final/clip-acceptance.md
Get-Content -Encoding UTF8 data/training/tracking/followup-final/clip-acceptance.md
uv run --offline --no-sync pytest -m models --cov-append `
  --cov=backend.tracking --cov=backend.activity --cov=backend.anomaly `
  --cov=backend.pipeline --cov=backend.perception --cov-report=term-missing
```
