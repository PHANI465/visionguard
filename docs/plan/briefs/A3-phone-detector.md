# Brief A3: Fine-tune the phone detector on external data (Codex, wave 3)

**Worktree / branch:** `..\yCiC-wt\perception` on `feat/perception` (fast-forwarded to `main` by the lead; waves 0–2 are merged).
**Read first:** `AGENTS.md`, `docs/plan/reports/A2-perception-quality.md`, `A2-detector-matrix.md`, `A2-oep-eval.md`, `B2-intelligence-quality.md`, `docs/plan/03-DATA.md`, `scripts/finetune_detector.py`, `scripts/download_models.py`, `backend/objects/detector.py`.
**Goal:** the YOLO detector finds the phone a person holds in front of a webcam (the back of the phone at chest height, often cut off by the frame edge). Today it finds 4 of 17 such phones (`A2-detector-matrix.md`). Teach it from an external, properly licensed dataset without losing the other classes the pipeline depends on.

## Why this is the next fix
A2 reached 79.4% `phone_visible` recall only by stacking CLIP region recognition, a lens-geometry proposer and an evidence hold on top of a detector that rarely sees handheld phones. `idle.mp4` is still 64% (4 of B2's 26 idle errors are missed phones), and CLIP reads a shirt logo as a phone. A detector that sees the phone directly fixes the cause.

## You own
Your A/A2 paths (`backend/capture/ pose/ gaze/ objects/ perception/`, your test dirs, `scripts/download_models.py`, `scripts/benchmark_pipeline.py`, `scripts/evaluate_perception.py`, `scripts/finetune_detector.py`), plus these new paths: **`scripts/prepare_detector_data.py`**, **`notebooks/finetune_detector.ipynb`**, `tests/test_scripts/test_prepare_detector_data.py` and `tests/test_scripts/test_finetune_detector.py` (create `tests/test_scripts/` if missing). `scripts/evaluate_pipeline.py`, `backend/config.py` and `backend/core/**` are lead-owned: run them, don't edit them.

## Hard rules for this brief
1. **Test data stays test data.** Never train, calibrate, pick checkpoints or pick thresholds on `data/sample_videos/**` or `data/external/oep/**`. `finetune_detector.py` already refuses those paths; keep that guard and extend it to the new script. Choose the checkpoint and confidence on the external validation split only. Then score each finished candidate (at most 3) once on the clips, and report every candidate you scored, not only the best.
2. **Keep the 80-class head.** `person`, `book`, `laptop` and `tv` feed `person_count`, `no_person`, `book_visible` and `second_screen_visible`. Train the full COCO-80 model with the external labels mapped onto COCO class ids. Do **not** train a phone-only head, and don't add a second detector (latency).
3. **License first.** Use only data whose license allows training and publishing the derived weights (CC BY, CC0, MIT, Apache). Reject non-commercial, research-only or unknown licenses. Put a license table (source, license, image count, attribution method) in the report. Never commit images or labels: everything goes in `data/external/<name>/`, which is git-ignored. Write an attribution manifest (image IDs plus source) next to the data and summarize it in the report.
4. **Everything on E:.** Data, caches and runs go under the repo (`data/external/`, `models/finetunes/`) or `E:\.devcache`. Budget about 15 GB of disk for data. RAM is 16 GB: `workers=0`, a small batch, and no training while a Docker build is running (Cursor is building images for stream E). Check `docker ps` / Task Manager first.
5. **No CUDA.** Training runs on the CPU. Read "Compute budget" below.

## Data
**Primary source: Open Images V7, class "Mobile phone"** (images CC BY 2.0, boxes CC BY 4.0; check both on the official site and cite it). Images where a phone box overlaps a `Person`/`Man`/`Woman`/`Boy`/`Girl` box are handheld phones; those are the images that matter.
* Take train images from OI's own train split, and validation/test from OI's validation/test splits, so no image lands in two splits. Target about 3,000 handheld-phone train images, plus OI val/test handheld subsets of a few hundred each. You pick the download method (FiftyOne zoo with a class filter, or the official box CSVs plus image IDs), but it must not pull the full dataset. Put any new dependency in a new `data` dependency group in `pyproject.toml` (not the `ml` extra) and list it in the report.
* **Class mapping onto COCO ids:** `Mobile phone`→`cell phone`; `Person/Man/Woman/Boy/Girl`→`person`; `Book`→`book`; `Laptop`→`laptop`; `Television`/`Computer monitor`→`tv`. Add any other mapping you need and justify it in the report.
* **Missing labels.** OI images are not labeled for all 80 COCO classes. An unlabeled person or laptop would teach the model that those are background. Pseudo-label the COCO classes that OI did not annotate in that image with the *base* yolov8s at confidence ≥ 0.5 (make it a named constant). **Never pseudo-label `cell phone`**: that is the class being fixed.
* **Replay against forgetting:** add about 2,000 COCO train2017 images that contain person, book, laptop, tv or cell phone, with their original labels (annotations CC BY 4.0; record the per-image Flickr licenses in the manifest). Tune the mix ratio on the validation split.
* Optional, only if OI handheld recall stalls: one Roboflow Universe project with a **CC BY 4.0** license that labels the phone *and* the person (e.g. "personandphone"). It needs a Roboflow key from the human; ask in the report instead of blocking.

`scripts/prepare_detector_data.py` builds all of the above into one YOLO-format directory (`data/external/handheld_phone/data.yaml` with images/labels per split and the manifest). It is deterministic (seeded) and idempotent: a re-run with the same arguments reuses what was downloaded.

## Training and export (`scripts/finetune_detector.py`)
* Base: `yolov8s.pt` (the deployed default), `imgsz=480` (the deployed input size). Keep augmentations on (mosaic and translate produce the frame-edge cut-off phones we need). You may freeze the backbone if it improves the validation score per CPU hour; report what you chose.
* **Export INT8, not FP16.** FP16 yolov8s at 480 measured 336 ms p95 against the 150 ms budget (`A2-detector-matrix.md`). Export INT8 OpenVINO via NNCF, calibrated on the external **validation** split, with the same settings `download_models.py` uses for the default.
* `--install` copies the result to `models/yolov8s_phone_480_int8_openvino_model` (and `models/yolov8s_phone.pt`), so `OBJECT_MODEL=yolov8s_phone_480_int8` selects it through the existing `model_path()`. **`Settings.object_model` stays `yolov8s_480_int8`.** Fine-tuned weights can't be downloaded by a fresh clone yet. Hosting them (GitHub release or Hugging Face) and switching the default are lead/human decisions made after this brief. Fine-tuned Ultralytics weights are AGPL-3.0 derivatives; say so in the report.
* Replace the current comparison with **per-class** precision, recall and mAP50 for cell phone, person, book, laptop and tv, base vs fine-tuned, on (a) the OI handheld test subset and (b) a COCO val2017 subset with the same five classes. Report wall time per epoch.

## Compute budget
Measure one epoch first. Size the dataset and epochs so a full run is **≤ 8 h on this CPU** (run it in the background, overnight is fine). If that budget can't reach the targets, stop and report the measured numbers, and leave `notebooks/finetune_detector.ipynb` working. **You don't push anything to Kaggle**; the human decides whether to run the notebook there on a free GPU. The notebook runs the same `prepare_detector_data.py` and `finetune_detector.py` commands on Kaggle or Colab (GPU if available), then downloads `yolov8s_phone.pt` so INT8 export and evaluation happen on this laptop. Keep logic in the scripts and only glue in the notebook.

## Acceptance (the lead runs these on your branch)
Everything below runs with `OBJECT_MODEL=yolov8s_phone_480_int8`, unless it is a base-vs-fine-tuned comparison.

1. **External held-out** (OI handheld test subset, conf 0.25, IoU 0.5): cell-phone recall ≥ base **+15 points**, precision no more than 5 points below base.
2. **No forgetting** (COCO val2017 subset): mAP50 for person within **1 point** of base; book, laptop and tv within **2 points**.
3. **Raw detector on our clip frames** (the `A2-detector-matrix.md` sampling: 0.5 FPS, YOLO only): phone recall above the base's 4/17; report the number. Book recall must not drop below 2/11.
4. **End-to-end** (`uv run python scripts/evaluate_pipeline.py --profile exam_strict`):
   * `phone_visible` recall: `idle.mp4` ≥ **75%** (was 64%), `phone.mp4` ≥ 90% (was 90%).
   * `phone_visible` FP on focused_work ≤ **1.5%** (was 1.5%).
   * Every other A2 signal target still met.
   * Activity accuracy overall ≥ 90.6% (B2), and every B2 alert check still passes (no medium/high during focused work, phone.mp4 high ≤ 3 s after 27 s).
5. **Ablation:** repeat item 4 with the CLIP region stage off (`YoloObjectDetector(..., regional=False)`, exposed through a flag on `evaluate_perception.py`; don't change the default). If the fine-tuned detector alone meets the phone targets, say so: dropping CLIP saves a thread and removes the shirt-logo FP, and the lead decides that later.
6. **OEP generalization** (`evaluate_perception.py --oep --oep-fps 0.5`, never tuned on): phone (code 5) inside intervals ≥ 73%, outside ≤ 14.5% (the A2 numbers). Re-check whether the glasses wearcam is still boxed as a phone.
7. **Latency:** `uv run python scripts/benchmark_pipeline.py` with the fine-tuned IR: p95 ≤ 150 ms, ≥ 4.8 FPS.
8. Gates: `uv run ruff check . ; uv run ruff format --check . ; uv run mypy backend scripts ; uv run pytest` and `uv run pytest -m models` green, ≥ 90% coverage on owned packages.
   * Unit tests (synthetic, no downloads): class mapping, pseudo-label merge (never `cell phone`, never overwriting a human label), the split-leakage guard, the sample_videos/OEP guard, manifest writing.
   * A `models`-marked end-to-end smoke test on `coco8.yaml` (1 epoch, INT8 export, `--install` into a temp `models_dir`).

If item 1 or 4 misses after an honest run, don't fit to the clips. Report the numbers, the per-epoch curve and what you would try next.

## Report
`docs/plan/reports/A3-phone-detector.md` must cover:
* the license table and dataset composition (counts per source, split and class);
* the class mapping and pseudo-label stats;
* the training config and wall time;
* every acceptance item, base vs fine-tuned, with the region on/off ablation and every candidate you scored;
* deps added, deviations from the brief, contract requests and known limits;
* exact commands to rebuild the data, train, install and evaluate.
