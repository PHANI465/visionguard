# Brief A2: Perception signal quality on real clips (Codex, wave 2)

**Worktree / branch:** `..\yCiC-wt\perception` on `feat/perception` (already fast-forwarded to `main`; all W1 work is merged).
**Read first:** `AGENTS.md`, your W1 report, `docs/plan/03-DATA.md` (labeling rules), `docs/plan/reports/eval-baseline-W1.md` (the lead's baseline run), `scripts/evaluate_pipeline.py`.
**Goal:** the perception signals are right on the 8 labeled clips in `data/sample_videos/` (now present in your worktree), and stay within the latency budget.

## Owned paths
Same as W1 (`backend/capture/ pose/ gaze/ objects/ perception/`, `scripts/download_models.py`, `scripts/benchmark_pipeline.py`, your test dirs), plus **`scripts/evaluate_perception.py`** and **`scripts/finetune_detector.py`** (new). `scripts/evaluate_pipeline.py` is lead-owned: run it, don't edit it. Contract changes go through `CONTRACT_REQUESTS.md` as before.

## Baseline problems (lead's end-to-end run, exam_strict, 2026-12-03)
Overall activity accuracy was 62.9%. The perception-side causes:

1. **Phone held at chest height is missed.** In `phone.mp4` 27–39 s you text with the phone at chest height (large, partly cropped at the bottom of the frame) and nothing is detected. The phone is only found once it is at the ear (42 s). `idle.mp4` 6–21 s has the same problem.
2. **A book produces a second person.** `book.mp4` 20–28 s: holding an open book raised `second_person` (person_count ≥ 2) to HIGH, a false alarm. Find which branch produces it (a YOLO person box on the book? pose on the book?) and fix it at the source.
3. **Gaze calibration is poisoned.** `look_away.mp4` has only 3 s of frontal pose before the head turns. The estimator's median baseline is learned during the first window, so it learns "looking away" as center, and looking up/down/sideways then reads as on-screen. Calibration must be robust: accept calibration samples only near a frontal absolute pose, fall back to a frontal prior until enough clean samples exist, and keep an absolute guard (e.g. |yaw| beyond a limit is always off-screen, regardless of baseline). Put every threshold in your existing frozen dataclasses.
4. **`pose_present` is lost when the subject turns or leans.** `talking.mp4` ~8 s: the subject turned sideways and the `absent` rule fired although the person is plainly in frame. When YOLO sees a person overlapping the primary subject region, `pose_present` (or `person_count ≥ 1`) must stay true. Make the signals consistent with each other.
5. **Reading posture.** `book_visible` recall during `reading` (book.mp4 16–38 s) must be measured and fixed if low.
6. **Phantom person on the empty chair** (`absent.mp4`, added 2026-12-03, run `git merge --ff-only main` to get its labels). While the frame is empty (16–33.5 s) the pose landmarker reports a body on the empty office chair in ~35% of frames, and `person_count` follows `pose_present` exactly, so `no_person` recall is only 40%. No face is detected anywhere in that span. A pose-only detection with no face and no YOLO person box (or low landmark visibility) must not count as present. Fix it without regressing problem 4 (a turned/leaning person with no face must stay present when YOLO confirms the person).
7. **Generalization check on OEP (second test set).** The OEP proctoring dataset (Atoum et al., 24 subjects, webcam above the monitor) is at `data\external\oep\OEP database\subject*/` (`<name>1.avi` = webcam, `gt.txt` = `MMSS MMSS type` cheat intervals). Read it by absolute path; do not copy it into your worktree or commit any of it (license unknown: evaluation only, no redistribution). Add `--oep` to `scripts/evaluate_perception.py` that reports, per cheat type, how often phone/book/person≥2/gaze-off fire inside vs. outside the labeled intervals. Take the type numbering from the paper (IEEE Trans. Multimedia 2017), not from guessing, and state the mapping in the report. **Never train or tune thresholds on OEP**; it exists to catch overfitting to the lead's 8 clips. No hard target: report the numbers.

## Deliverables
1. **`scripts/evaluate_perception.py`**: runs only the perceptor (no activity/anomaly) over every labeled clip. Writes `docs/plan/reports/perception-eval-<date>.md` with per-second signal tables, recall/false-positive figures matching the definitions in `scripts/evaluate_pipeline.py`, and a per-branch latency summary. Cache the per-frame `FusedFeatures` (vector + signals + timestamp) as `.npz` + `.jsonl` in the format `backend/activity/recordings.py` already reads (`data/training/clips/<clip>.npz`), with labels from `labels.csv`, so stream B can iterate without running models. Coordinate the format by reading B's `recordings.py`/`collect_training_data.py`, not by changing them.
2. Fixes for problems 1–5 above. Each fix gets a unit test with a synthetic case, plus a `@pytest.mark.models` test on the real clip that asserts the target below.
3. **Detector choice.** Benchmark `yolov8n`, `yolov8s`, `yolo11n` and `yolo11s` exported to OpenVINO (FP16 and INT8 via NNCF if it fits) at `imgsz` 640 and 480 on these clips. Pick the best phone/book recall that keeps **p95 ≤ 150 ms total and ≥ 4.8 FPS** (`scripts/benchmark_pipeline.py`), and make it the default in `download_models.py`/settings (`Settings.object_model` is lead-owned, so put the recommended value in a contract request if it must change). Report the table.
4. **`scripts/finetune_detector.py`** (CPU, Ultralytics): fine-tune the chosen detector on a YOLO-format dataset directory (`--data data/external/<name>/data.yaml`), export it to OpenVINO, and evaluate it on held-out images. It must also write a markdown comparison against the base model. Never train or tune on frames from `data/sample_videos/`, since those are the test set. If no external dataset is present yet, the script must exit with a clear message. Prove it works with a tiny public dataset Ultralytics downloads itself (e.g. `coco8.yaml`, 1 epoch) in a `models`-marked test.

## Acceptance (the lead runs these on your branch)
* `uv run python scripts/evaluate_pipeline.py --profile exam_strict` signal sections:
  * `phone_visible` recall on phone_use ≥ **80%** (baseline 21%). *Lead amendment 2026-12-03:* measured per clip, `phone.mp4` ≥ 80% and the improvised `idle.mp4` ≥ 55% (combined result reported as-is: 79.4%)
  * `person_count>=2` recall on multiple_people ≥ **90%** (baseline 98%; keep it)
  * `gaze_off_screen` recall on looking_away ≥ **85%** (baseline 37%)
  * `book_visible` recall on reading ≥ **70%** (baseline **0%**: the book is never detected)
  * false-positive rates on focused_work: `phone_visible` ≤ 2%, `person_count>=2` ≤ 1%, `gaze_off_screen` ≤ 5%, `no_pose` ≤ 2%
  * `book.mp4`: no `second_person` / `multiple_faces` anomaly at any level
  * `no_person` recall on absent ≥ **95%** (baseline 40%), with `no_pose` FP on focused_work still ≤ 2%
* `uv run python scripts/benchmark_pipeline.py` on the webcam: p95 ≤ 150 ms, ≥ 4.8 FPS.
* `uv run pytest` and `uv run pytest -m models` green; ruff, format and `mypy backend scripts` clean; ≥ 90% coverage on owned packages.
* Report `docs/plan/reports/A2-perception-quality.md` with before/after numbers for every metric above.
