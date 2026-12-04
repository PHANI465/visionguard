# Stream B handoff

2026-12-03 · `feat/intelligence` · Windows, Python 3.11.14, CPU

The full suite passed all 46 tests. The three-minute file replay produced the expected 1,177 ordered events. Two-epoch synthetic training and held-out evaluation completed in 28.9 seconds, including command startup.

## Delivered files and commits

| Commit | Files or directory | Change |
|---|---|---|
| `5edd7bd` | `backend/anomaly/rules.py` | Per-rule duration, activation, cooldown and maximum active severity |
| `6622a24` | `backend/anomaly/baseline.py` | Clean-frame selection, Ledoit–Wolf fit and chi-square tail scoring |
| `211712e` | `backend/anomaly/scorer.py` | Timestamp-adjusted EMA, level hysteresis and event cooldown |
| `6775f22` | `data/rules/*.json`, `backend/anomaly/profiles.py` | Three validated built-ins and their loader |
| `885ff6c` | `backend/activity/heuristic.py` | Ten ordered activity labels and timestamp-derived wrist motion |
| `b0e685a` | `backend/activity/{_gru,model,hybrid}.py` | CPU GRU, checkpoint validation, deterministic overrides and hysteresis |
| `89a0799` | `backend/pipeline/runner.py` | Session thread, preview, status, snapshots and lifecycle events |
| `26e3b74` | `backend/pipeline/manager.py` | Synchronous open, capacity, ingest lookup, stop and shutdown |
| `276922f` | `backend/pipeline/worker.py` | Celery replay task and injectable database writer |
| `f9f0d12` | `backend/activity/recordings.py`, `scripts/{collect_training_data,train_activity_model,evaluate_activity_model}.py` | Recording, grouped splits, augmentation, training and evaluation |
| `e2dba9a` | Activity, anomaly, pipeline and scripts | Snapshot and sink failure handling, smoke data and strict checks |
| `22f3a5d` | `tests/test_activity/`, `tests/test_anomaly/`, `tests/test_pipeline/` | Acceptance, failure-path, model round-trip and collection tests |

The implementation uses the existing project dependencies and ML extra. A fresh-process check verified that building the heuristic-only classifier and importing the manager loads neither PyTorch nor Stream A.

## Verification

| Package | Covered statements | Statement coverage | Required |
|---|---:|---:|---:|
| Activity | 264 / 273 | 96.7% | 90% |
| Anomaly | 176 / 181 | 97.2% | 90% |
| Pipeline | 243 / 262 | 92.7% | 85% |
| Combined | 683 / 716 | 95.4% | |

- The full test run took 28.94 seconds with coverage enabled. Repository-wide Ruff lint and formatting passed for all 50 Python files. Strict mypy passed across the backend, scripts and Stream B tests (34 source files).
- The baseline test excluded 50 deliberately contaminated frames, then fitted exactly 150 samples across 27 dimensions. On 3,000 held-out Gaussian frames, 2,983 (99.43%) had deviation below 0.3 and 21 (0.70%) had nonzero deviation. A 5σ shift on three dimensions produced 0.9999997. The fitted precision matrix had condition number 1.00 on this isotropic fixture.
- The golden test checks every overlay, activity prediction, label transition, anomaly, periodic status and lifecycle event across 900 frames at 5 FPS. Calibration completed at frame 300. Phone severity rose to low, medium and high on frames 450, 452 and 455. Frame 459 began the phone activity segment. Replay ended with 900 processed frames.
- The training smoke run used ten generated recordings split 8/1/1 by file. Validation macro-F1 was 0.9914. The test recording contributed 67 windows covering all ten classes. These measurements describe generated patterns. Real-recording accuracy remains unmeasured. [Synthetic evaluation](activity-eval-2026-12-03.md)

## Integration decisions and limitations

- The runner scores every frame and classifies every stride, carrying forward the latest activity. Overlays use the preceding frame’s severity to preserve the specified emission order. Frame timestamps drive calibration, motion, smoothing, cooldowns, FPS and status cadence. During browser silence the runner uses the source’s reported idle age.
- Failed calibration moves the session to running with rule scoring, a zero deviation and an explanatory status message. The runner treats a live non-browser read timeout as reconnecting and returns to the appropriate state on the next frame.
- The manager opens a constructed source synchronously and hands that open source to the thread. Stream A supplies the concrete capture, perception and overlay factories at integration. The collector's live controls and offline CSV route were tested with injected sources and perception.
- With face blurring enabled, insufficient face boxes suppress only the snapshot. A snapshot storage error is logged and the anomaly still reaches the sink. The source drop counter defaults to zero if the source omits it.
- Stream D configures `configure_reprocessing(resolve)` in the worker process. Given a session UUID, the resolver returns `FileReplay(source_id, target_fps, profile, write_event, snapshots)`. The task forwards activity, anomaly and lifecycle events to that callback, including server-only fields, and returns the processed frame count. The worker path was exercised with the real runner and a recording callback. Live webcam, broker delivery and PostgreSQL persistence require the other streams’ integrations.
- The two lead requests cover all detected face boxes and the source drop-count/browser-age interfaces. [Contract requests](../CONTRACT_REQUESTS.md)

## Run from this worktree

```powershell
uv sync --locked --extra ml --group dev --python 3.11
uv run ruff check .
uv run ruff format --check .
uv run mypy --explicit-package-bases backend scripts tests/test_activity tests/test_anomaly tests/test_pipeline
uv run pytest --cov=backend.activity --cov=backend.anomaly --cov=backend.pipeline --cov-report=term-missing

uv run python scripts/train_activity_model.py --synthetic --epochs 2
uv run python scripts/evaluate_activity_model.py --synthetic
```

For real recordings, the collector writes one NPZ and a timestamp-aligned signals JSONL per session. Keys 1 through 0 follow the shared activity enum order. Space pauses recording and Q quits. Offline CSV intervals are half-open. Unlabeled intervals are excluded from training windows.

```powershell
uv run python scripts/collect_training_data.py --source 0 --out data/training/activities --subject subject01
uv run python scripts/collect_training_data.py --from-video clip.mp4 --labels labels.csv --subject subject02
uv run python scripts/train_activity_model.py --data data/training/activities --epochs 50 --out models/activity_gru.pt
uv run python scripts/evaluate_activity_model.py --data data/training/activities --model models/activity_gru.pt
uv run celery -A backend.pipeline.worker worker --pool=solo
```

The evaluator uses the checkpoint’s saved test filenames. Optional binary per-frame `event_labels` in the NPZ enable ROC AUC when both outcomes occur. Set `ACTIVITY_MODEL_PATH` to the trained checkpoint to enable model-assisted classification. The default checkpoint created by the acceptance command contains synthetic-trained weights.
