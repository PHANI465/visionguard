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
4. **The laptop is the bottleneck (lead amendment 2026-12-04).** 16 GB RAM, and Docker/WSL alone can take 8 GB; the machine already hung once from memory pressure. Data download and training run **on Kaggle**, not here (see "Where things run"). On the laptop: no full-dataset downloads, `workers=0`. Don't run anything heavy (`pytest -m models`, the evaluators, the benchmark, INT8 export) while a Docker build or the prod stack is running: check `docker ps` and free RAM first. Anything stored locally goes on E: (`data/external/`, `models/finetunes/`).
5. **Heavy-job lock (lead amendment 2026-12-04, all W3 streams).** B3 and C3 now build on the same laptop. Before any heavy local job (INT8 export from the Kaggle zip, the evaluators, the benchmark, `pytest -m models`), create the lock atomically: `New-Item ..\yCiC-wt\HEAVY.lock -ItemType File -Value "A3 <command> <ISO time>" -ErrorAction Stop`. If it exists and is under 3 h old, do non-heavy work and try again later. Delete it when done, also on failure.
6. **No CUDA locally.** Kaggle's GPU trains; this CPU only runs export, evaluation and latency.

## Data
**Primary source: Open Images V7, class "Mobile phone"** (images CC BY 2.0, boxes CC BY 4.0; check both on the official site and cite it). Images where a phone box overlaps a `Person`/`Man`/`Woman`/`Boy`/`Girl` box are handheld phones; those are the images that matter.
* Take train images from OI's own train split, and validation/test from OI's validation/test splits, so no image lands in two splits. Target about 3,000 handheld-phone train images, plus OI val/test handheld subsets of a few hundred each. You pick the download method (the official box CSVs plus image IDs, or FiftyOne zoo with a class filter), but it must not pull the full dataset, and it has to work inside a Kaggle notebook with internet on. Put any new dependency in a new `data` dependency group in `pyproject.toml` (not the `ml` extra) and list it in the report.
* **Class mapping onto COCO ids:** `Mobile phone`→`cell phone`; `Person/Man/Woman/Boy/Girl`→`person`; `Book`→`book`; `Laptop`→`laptop`; `Television`/`Computer monitor`→`tv`. Add any other mapping you need and justify it in the report.
* **Missing labels.** OI images are not labeled for all 80 COCO classes. An unlabeled person or laptop would teach the model that those are background. Pseudo-label the COCO classes that OI did not annotate in that image with the *base* yolov8s at confidence ≥ 0.5 (make it a named constant). **Never pseudo-label `cell phone`**: that is the class being fixed.
* **Replay against forgetting:** add about 2,000 COCO train2017 images that contain person, book, laptop, tv or cell phone, with their original labels (annotations CC BY 4.0; record the per-image Flickr licenses in the manifest). Tune the mix ratio on the validation split.
* Optional, only if OI handheld recall stalls: one Roboflow Universe project with a **CC BY 4.0** license that labels the phone *and* the person (e.g. "personandphone"). It needs a Roboflow key from the human; ask in the report instead of blocking.

**Lead amendment 2026-12-04: held-out expansion.** The official OI val/test splits hold only 23/68 handheld-phone images (Kaggle Version 1, reproduced by Codex from the index CSVs: few phone images also carry a person box). From Version 2 on:
* Reserve extra val (~327) and test (~282) images from eligible OI **train** images before fitting. Freeze the ID lists in the repo and assert pairwise disjointness by image ID, Flickr ID and file hash.
* Draw the reserved images only from images whose phone and person boxes are all manually drawn (`xclick`). OI train is not exhaustively box-annotated, so an unlabelled phone there turns a correct detection into a false positive. Report **precision on the reserved sets as indicative only**; the precision gate (item 1) is judged on the official test subset plus COCO.
* Use expanded val for checkpoint selection and INT8 calibration. Report the official 68-image test subset separately, so Version 1 and Version 2 compare like for like. Version 1 trained on some of the newly reserved images, so it may only be scored on the official subsets.

**Lead amendment 2026-12-04: Version 1 result, item 1 restated, Version 2 on hold.**
* **Version 1 result** (trial 1: replay 1800, 8 epochs, freeze 10; about 20 s per epoch on a T4):
  * Open Images handheld test: base phone recall is already **98.6%**, so the "+15 points" gate cannot be met and does not measure our failure mode. Base finds 4 of 17 phones on our clip frames.
  * The fine-tuned model lost precision (89.0% → 68.9%) and forgot on COCO: person AP50 77.7 → 68.9, phone 45 → 27, book 20 → 16, laptop 62 → 53, tv 71 → 62.
* **Item 1 restated:** on the official OI test subset, phone recall ≥ base − 2 points and precision ≥ base − 5 points (do no harm). The improvement gate moves to item 3 (raw detector on clip frames, PyTorch weights allowed) and item 4 (end to end).
* **Version 2 is not launched** until (a) item 3 has been measured once for Version 1 and (b) the cause of the forgetting is found and fixed. Candidate causes:
  * people inside OI `IsGroupOf` boxes left unlabelled, so they are learned as background (mask those regions or drop those images);
  * classes that OI annotated only partly, which are not pseudo-labelled;
  * learning rate and optimizer too aggressive for a fine-tune;
  * too little COCO replay.

**Lead decision 2026-12-04: A3 closes as a documented negative result.**
* Item 3 for Version 1, on 248 clip frames: phone 4/17 (base PyTorch 3/17, deployed INT8 4/17), book 0/11, and still no phones on idle.mp4. Open Images does not teach the webcam failure mode, so Version 2 is not run.
* The deployed detector stays `yolov8s_480_int8` plus the A2 CLIP region stage. Nothing is installed or hosted.
* The tooling merges with the forgetting fixes applied as defaults, so the next run starts from a known-good recipe:
  * drop images that contain group boxes;
  * pseudo-labels per instance, never over a human box;
  * AdamW with lr0 5e-4 and zero warm-up bias learning rate;
  * about 4:1 COCO replay.
* Domain-matched data (consented webcam recordings of phone backs at chest height, kept separate from the test clips) is collected later, alongside the GRU recording session, as a future brief.

`scripts/prepare_detector_data.py` builds all of the above into one YOLO-format directory (`<root>/handheld_phone/data.yaml` with images/labels per split and the manifest). `--root` defaults to `data/external/` locally and is `/kaggle/working` in the notebook. It is deterministic (seeded) and idempotent: a re-run with the same arguments reuses what was downloaded.

## Training and export (`scripts/finetune_detector.py`)
* Base: `yolov8s.pt` (the deployed default), `imgsz=480` (the deployed input size). Keep augmentations on (mosaic and translate produce the frame-edge cut-off phones we need). Pick epochs and freezing on the validation split; report what you chose.
* **Export INT8, not FP16.** FP16 yolov8s at 480 measured 336 ms p95 against the 150 ms budget (`A2-detector-matrix.md`). Export INT8 OpenVINO via NNCF, calibrated on the external **validation** split, with the same settings `download_models.py` uses for the default.
* `--install` copies the result to `models/yolov8s_phone_480_int8_openvino_model` (and `models/yolov8s_phone.pt`), so `OBJECT_MODEL=yolov8s_phone_480_int8` selects it through the existing `model_path()`. **`Settings.object_model` stays `yolov8s_480_int8`.** Fine-tuned weights can't be downloaded by a fresh clone yet. Hosting them (GitHub release or Hugging Face) and switching the default are lead/human decisions made after this brief. Fine-tuned Ultralytics weights are AGPL-3.0 derivatives; say so in the report.
* Replace the current comparison with **per-class** precision, recall and mAP50 for cell phone, person, book, laptop and tv, base vs fine-tuned, on (a) the OI handheld test subset and (b) a COCO val2017 subset with the same five classes. On Kaggle, compare the PyTorch weights. On the laptop, re-run (a) on the INT8 IR to show INT8 costs ≤ 2 points of phone recall. Report wall time per epoch.

## Where things run (lead amendment 2026-12-04: Kaggle is the main path)
**Kaggle (free GPU, run by the human):** data preparation, training and the PyTorch comparison.
* `notebooks/finetune_detector.ipynb` must run on Kaggle **self-contained**. The repo is not public, so the notebook can't clone it. Generate the notebook from the scripts (for example `scripts/build_kaggle_notebook.py` inlines the modules it needs into `%%writefile` cells), and add a test that fails when the committed notebook is out of date with the scripts. Logic lives in the scripts, never hand-copied into cells. The Kaggle-side code must not need `backend/` (so no `Settings`, no MediaPipe). Move anything it shares, such as the class mapping and the sample_videos/OEP guard, into a dependency-light module both sides import.
* Its first cell checks for a GPU and internet and fails with a clear message otherwise.
* It finishes by writing **one** zip under `/kaggle/working/` for the human to download. The zip holds:
  * `best.pt`, `last.pt` and `results.csv`;
  * the PyTorch comparison report;
  * the attribution manifest;
  * the OI handheld **val** and **test** subsets (at most 500 images each, with labels), so INT8 calibration and the INT8 check run on the laptop without a dataset download.
* Size it to finish well inside one Kaggle GPU session (Kaggle limits sessions to about 12 h; aim for ≤ 3 h).
* **You don't push anything to Kaggle and don't need Kaggle credentials.** Put the human's steps at the top of the notebook and in the report: import the notebook, turn on GPU and Internet, Run All, download the zip into `models/finetunes/`.

**Laptop (after the zip comes back):** `finetune_detector.py --from-run models/finetunes/<zip>` unpacks the zip, exports INT8 calibrated on the bundled val subset, runs the INT8 check on the bundled test subset, and with `--install` places the IR (see above). Acceptance items 3–7 run here.

**Before the human has run Kaggle:** finish everything else and test it locally on `coco8` (CPU, 1 epoch, through the same zip format). Then hand over with the report marked "waiting for the Kaggle run": the lead asks the human to run it and you finish items 1–7 afterwards in the same chat.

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
   * The notebook-in-sync test.
   * A `models`-marked end-to-end smoke test on `coco8.yaml` (1 CPU epoch, writing the same zip format Kaggle produces, then `--from-run` INT8 export and `--install` into a temp `models_dir`).

If item 1 or 4 misses after an honest run, don't fit to the clips. Report the numbers, the per-epoch curve and what you would try next.

## Report
`docs/plan/reports/A3-phone-detector.md` must cover:
* the license table and dataset composition (counts per source, split and class);
* the class mapping and pseudo-label stats;
* the training config and wall time;
* every acceptance item, base vs fine-tuned, with the region on/off ablation and every candidate you scored;
* deps added, deviations from the brief, contract requests and known limits;
* exact commands to rebuild the data, train, install and evaluate.
