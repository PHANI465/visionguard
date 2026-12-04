# B3 multi-person tracking

## Status

Implemented on `feat/intelligence` after bringing in W3 contracts at `7802597`. Real-model acceptance is pending. The worktree has `labels.csv` and lacks `people.csv`, `phone_episodes.csv`, the two new consented clips, and local OEP data. The last preflight found 1.64 GiB available against the B3 requirement of 5 GiB.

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

| Brief item | Status |
|---|---|
| 1. OEP false- and true-match rates | Pending dataset and heavy gate |
| 2. Identity on original and new clips | Pending B3 annotations, new clips and heavy gate |
| 3. Presence | Pending clip acceptance |
| 4. Phone episodes and interaction | Pending clip acceptance |
| 5. B2 and A2 regression | Pending full perception evaluator |
| 6. Added tracking p95 and pipeline latency/FPS | Pending model benchmark on focused and second-person clips |
| 7. OEP test switches per minute | Pending dataset, proctor intervals and heavy gate |
| 8. Ruff, mypy, pytest and coverage | See local verification below |

### Local verification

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

### Real-model commands

Use rule 5 for each run. Require at least 5 GiB free, confirm Docker is idle apart from the dev services, acquire the shared heavy-job lock atomically and release it after the command. Inference and evaluation run with no data loader workers.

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
