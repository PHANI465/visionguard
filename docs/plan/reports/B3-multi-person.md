# B3 multi-person tracking

## Status

The eight original clips were evaluated on `feat/intelligence` on 2026-12-04 using the ground truth from `fb6327f`. The lead authorized a 3 GiB RAM floor for this acceptance run. Identity, presence, phone episode and regression gates missed. Latency passed. OEP comparisons and the two new clips remain pending data.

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

## Provisional thresholds

| Decision | Default |
|---|---|
| ByteTrack lost buffer | 10 tracker updates, nominally 2 s at 5 FPS |
| Presence absence and visible-state confirmation | 0.6 s missing and 0.4 s sustained visible change |
| Re-ID | Cosine after position penalty ≥ 0.92, center radius 0.35 of normalized image coordinates, pending wait up to 0.6 s |
| Appearance | Up to 4 embeddings per person, refresh every 2 s |
| Seat and subject | 1.4 s seat settle and 1.4 s replacement confirmation |
| Phone episode | 1.6 s to open, gaps up to 1.0 s bridged |

All tracking durations use frame timestamps. The OEP tune split has yet to select operating values. Clothing changes, similar outfits, long moves and crowded scenes may defeat this setup.

## Acceptance and verification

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

## Local verification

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

This acceptance used the lead's 3 GiB exception. For other runs, use rule 5 with 5 GiB free. Confirm Docker is idle apart from dev services, acquire the shared heavy-job lock atomically and release it after the command. Inference and evaluation run with no data loader workers.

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

No dependency or weight downloads. Production defaults to the local HSV implementation pending OEP comparison. The A2 object detector exposes a largest-box region score and a shared class hold, so B3 limits use of that evidence when ownership is ambiguous. Asked for explicit ROI and per-class evidence ownership in [CONTRACT_REQUESTS.md](../CONTRACT_REQUESTS.md).
