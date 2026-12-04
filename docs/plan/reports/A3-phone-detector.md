# A3 phone detector

**Status: waiting for the Kaggle run artifacts.** The lead started Version 1 on a T4. Its data step returned 23 official Open Images validation images, 68 official test images and 500 COCO val2017 images. The Version 2 notebook implements the held-out expansion within the limits of the official annotations. Model metrics and the local COCO8 smoke, model suite and coverage gate are still pending. The Version 2 preflight found 3.09 GiB of free RAM, below the 5 GiB minimum.

## Kaggle handoff

Import [the generated Version 2 notebook](../../../notebooks/finetune_detector.ipynb) into Kaggle, enable GPU and Internet, and select **Run All**. Download `/kaggle/working/visionguard-phone-v2-run.zip` into `models/finetunes/` in this worktree. The first code cell checks the GPU and the public data and package endpoints. It installs the same Ultralytics version pinned in the repo. The notebook embeds its source and frozen ID lists.

The ZIP contains the selected run's best and last PyTorch weights, its curve, both trials' epoch curves, the validation selection results, per-class PyTorch comparison, attribution manifest, and the original-label Open Images val/test photos. Each bundled split is capped at 500 images. Fine-tuned Ultralytics weights are AGPL-3.0 derivatives. The lead owns hosting and default-model decisions. [Ultralytics license](https://www.ultralytics.com/license)

## Data and attribution

| Source | Photo license from source metadata | Box license | Target images | Attribution |
|---|---|---|---:|---|
| Open Images V7 train | CC BY 2.0 for photos listed with that license | CC BY 4.0, Google LLC | 783 overlap candidates before license and deduplication, with 175 reserved from fitting | Open Images ID, original Flickr page, title, photographer as supplied, license and download URL |
| Open Images V7 official validation and test | Same as train | CC BY 4.0, Google LLC | 23 validation and 68 test | Same as train |
| Open Images V7 train hold-outs | Same as train | CC BY 4.0, Google LLC | 110 reserved for validation and 65 for test | Same as train, with upstream `source_split=train` and a distinct run split |
| COCO train2017 | Allowlisted individual Flickr licenses. The COCO 2017 annotation catalog identifies CC BY 2.0 entries. | CC BY 4.0, COCO Consortium | 2,200 prepared, 1,800 or 2,200 used | COCO image ID, original Flickr photo page, download URL and per-image license |
| COCO val2017 subset | Same filtering as train2017 | CC BY 4.0, COCO Consortium | up to 500 | Same as train2017 |

The script checks each image's license field against its CC BY 2.0, CC BY 4.0 and CC0 URL allowlist before downloading it. COCO's unknown, NC, ND and share-alike licenses are excluded under the brief's allowlist. The selected image counts and the human and pseudo box counts by class and source split will be in the returned `run.json` and `attribution.jsonl`. These are targets until the Kaggle run. Attribution uses the attribution record in the supplied metadata. Flickr pages provide the original COCO creator credits. Open Images recommends checking the original license when reusing an individual photo. [Open Images V7 licenses](https://storage.googleapis.com/openimages/web/factsfigures_v7.html#licenses) · [Open Images V7 downloads and metadata](https://storage.googleapis.com/openimages/web/download_v7.html) · [COCO terms](https://cocodataset.org/dataset/termsofuse.htm)

The data script downloads official annotation indexes and individual selected images from the CVDF Open Images mirror and COCO's AWS bucket. It uses OI's own train, validation and test splits and reserves external held-out samples before picking training samples. Flickr photo IDs exclude known cross-source overlaps. SHA-256 catches identical image files across splits even if renamed. Samples with visually equivalent re-encodes and no shared Flickr ID can still evade those checks. Sample selection and replay order are seeded. Reruns use cached images and metadata. [Open Images image mirror](https://github.com/cvdfoundation/open-images-dataset#download-images-with-bounding-boxes-annotations) · [COCO downloads](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/download.htm)

### Version 2 held-out expansion

The official indexes contain 105 validation and 360 test images with any phone box. The valid, non-group, non-depiction filter leaves 98 and 347. A valid person box exists on 26 and 72 of those images. The overlap requirement leaves 23 and 68. All 91 pass the metadata and license checks.

The official train annotation index contains 4,312 images with any phone box, 783 with valid phone/person overlap, and only 175 overlapping images whose **every** phone and mapped person box is `xclick`. All 175 pass the image metadata license and Flickr-ID checks. The frozen lists use a seeded SHA-256 ordering and allocate 110 validation and 65 test additions, which give **133 images per expanded split**. The requested 350 per split is unattainable under the all-`xclick` rule with this source. The 133-image calibration set remains below the exporter's recommended 300. The training index likewise contains fewer handheld candidates than the original 3,000-image target. These counts come from annotation and image index metadata. [Open Images V7 source and annotation format](https://storage.googleapis.com/openimages/web/download_v7.html)

The mirror returned object metadata for all 266 held-out images, with distinct ETag and byte-length pairs. The notebook verifies file SHA-256 after retrieving the images.

The preparation and fitting paths assert pairwise disjointness by image ID, Flickr ID and file SHA-256. They reject missing frozen IDs and validate the official subset sizes. Version 1's Open Images scores use its bundled official sets only. Version 2 reports official, expanded and reserved test metrics, with the official subset retained for the Version 1 comparison. Expanded recall is the main +15-point gate. Precision is judged on the official test subset and COCO. Precision and AP50 for the reserved and expanded sets are indicative because OI train boxes are incomplete. Expanded validation serves checkpoint selection and the INT8 calibration set.

| Open Images labels | COCO class | Zero-based ID |
|---|---|---:|
| Mobile phone | cell phone | 67 |
| Person, Man, Woman, Boy, Girl | person | 0 |
| Book | book | 73 |
| Laptop | laptop | 63 |
| Television, Computer monitor | tv | 62 |

An OI image qualifies when a human phone box overlaps a human person box. The conversion omits group and depiction boxes and collapses nearly identical same-class boxes. COCO replay round-robins the five target classes and keeps the original annotations for all COCO classes, excluding crowd boxes because the YOLO text format has no crowd flag. Base YOLOv8s adds boxes at confidence ≥ 0.50 only for COCO classes without a human box in that training image. Phone boxes always come from humans. Validation, test and COCO use original labels. Reflecting incomplete Open Images annotation, the report shows absent-class recall/AP as n/a, and some apparent false positives may be unlabeled objects. The overlap test selects a proxy for handheld phones and can select incidental overlaps.

## Training and export

| Trial | COCO replay images | Epochs | Layers frozen |
|---|---:|---:|---:|
| 1 | 1,800 | 8 | 10 |
| 2 | 2,200 | 12 | 0 |

Both configurations use the full COCO-80 `yolov8s.pt` head at 480 px, AdamW, batch 16, seed 42, mosaic and translation. This is a joint validation comparison of two presets. Each trial's best epoch comes from Ultralytics validation fitness on OI val. The winner uses phone F1 at confidence 0.25 on that same external validation split. The best validation F1 over 0.25/0.35/0.45 is recorded separately as a confidence candidate. The acceptance comparison uses confidence 0.25 with IoU 0.5 and the operational checks use the existing configured confidence. Per-epoch wall times come from `results.csv` and `run.json`. The under-three-hour target is an estimate pending the Kaggle run.

The laptop command uses the bundled OI validation images for CPU OpenVINO INT8 calibration with NNCF and zero workers. The bundled OI test split is used for the IR check and compared with the saved PyTorch results on those same images. The command can install `models/yolov8s_phone_480_int8_openvino_model/` and `models/yolov8s_phone.pt`. The existing model selector accepts `OBJECT_MODEL=yolov8s_phone_480_int8`.

## Acceptance

The base values come from [A2 detector matrix](A2-detector-matrix.md), [A2 perception quality](A2-perception-quality.md), [A2 OEP evaluation](A2-oep-eval.md) and [B2 intelligence quality](B2-intelligence-quality.md). Zero finished candidates have been scored on the clips or OEP.

| Item | A2/B2 base | A3 target and status |
|---|---|---|
| 1. OI held-out phone | Pending Kaggle comparison | Recall gain ≥15 points and precision loss ≤5 points. INT8 phone recall loss ≤2 points versus selected PyTorch weights. Pending. |
| 2. COCO forgetting | Pending Kaggle comparison | Person AP50 within 1 point, book/laptop/tv each within 2 points. Both models' precision, recall and AP50 are reported for all five classes. Pending. |
| 3. Raw YOLO, clips at 0.5 FPS | Phone 4/17, book 2/11 | Phone above 4/17, book ≥2/11. Pending. |
| 4. End-to-end, CLIP on | Idle phone 64%, phone clip 90%, focused phone FP 1.5%, activity 90.6% | Idle ≥75%, phone ≥90%, FP ≤1.5%, activity ≥90.6%. All other A2 signals and B2 alert checks must pass. Pending. |
| 5. End-to-end, CLIP off | No comparable base in the reports | Repeat item 4 through the lead's activity and alert evaluator with CLIP disabled. Pending. |
| 6. OEP at 0.5 FPS | Code 5 phone 73.02%, outside 14.49%, wearcam frequently boxed | Code 5 ≥73%, outside ≤14.5%. Inspect raw phone boxes on sampled outside-interval frames for wearcam errors. Pending. |
| 7. CPU pipeline latency | A2 benchmark 128 ms p95 and 10.5 FPS capacity | p95 ≤150 ms, ≥4.8 FPS. Pending. |
| 8. Verification | — | Ruff lint/format, mypy and 28 synthetic tests passed, including notebook sync and split leakage by each identity. COCO8 CPU ZIP/export/install smoke, full pytest, model pytest, and owned-package coverage ≥90% are pending. |

## Reproduce

Build the notebook from the worktree.

```powershell
uv run python -m scripts.build_kaggle_notebook
```

The corresponding Kaggle cells fetch the base checkpoint and run these commands in `/kaggle/working`. The work directory for each training run is fresh.

```bash
python -m scripts.prepare_detector_data --root /kaggle/working --weights weights/yolov8s.pt --device 0
python -m scripts.finetune_detector --data /kaggle/working/handheld_phone/data.yaml --weights weights/yolov8s.pt --device 0 --work /kaggle/working/phone-training --out /kaggle/working/visionguard-phone-v2-run.zip
```

On the laptop, before each heavy job check `docker ps`, active Docker builds and available RAM. Require at least 5 GiB and no Docker build or production stack. Acquire `..\yCiC-wt\HEAVY.lock` atomically with `New-Item -ItemType File -ErrorAction Stop`, identifying A3, the command and the timestamp. Run one heavy command at a time and release the lock in `finally`.

```powershell
docker ps
Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory,TotalVisibleMemorySize
New-Item -ItemType Directory -Force models/finetunes | Out-Null
uv run python scripts/finetune_detector.py --from-run models/finetunes/visionguard-phone-v2-run.zip --out models/finetunes/a3-int8 --install
$env:OBJECT_MODEL = 'yolov8s_phone_480_int8'
uv run python scripts/benchmark_pipeline.py --detector-matrix models/finetunes/a3-int8/clip-detector.md --matrix-fps 0.5 --matrix-candidate $env:OBJECT_MODEL
uv run python scripts/evaluate_pipeline.py --profile exam_strict --out models/finetunes/a3-int8/clip-pipeline.md --json models/finetunes/a3-int8/clip-pipeline.json
uv run python scripts/evaluate_perception.py --no-region --profile exam_strict --out models/finetunes/a3-int8/clip-ablation.md
uv run python scripts/evaluate_perception.py --oep --oep-fps 0.5 --oep-root 'data/external/oep/OEP database' --oep-phone-examples data/external/oep/a3-phone-examples --out models/finetunes/a3-int8/oep.md
uv run python scripts/benchmark_pipeline.py --source data/sample_videos/focused.mp4 --out models/finetunes/a3-int8/benchmark.md
```

The OEP command expects the held-out dataset under `data/external/oep/` in this worktree. It saves up to four examples per subject, at least 60 seconds apart, outside labeled intervals. Use the rendered boxes for the wearcam check.

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy backend scripts
uv run mypy tests/test_scripts
uv run pytest tests/test_scripts -m 'not models' --basetemp=models/finetunes/pytest-unit
uv run pytest tests/test_scripts/test_finetune_detector.py -m models --basetemp=models/finetunes/pytest-smoke
$env:OBJECT_MODEL = 'yolov8s_phone_480_int8'
uv run pytest --cov=backend --cov-report=term-missing --basetemp=models/finetunes/pytest
uv run pytest -m models --basetemp=models/finetunes/pytest-models
Remove-Item Env:OBJECT_MODEL
```

The isolated COCO8 smoke uses one CPU epoch at 160 px. It partitions COCO8's four validation photos into two calibration and two comparison photos. It exercises the same archive and INT8 CLI in a temporary model directory. The tiny fixture provides a toolchain check, and its weights are for local testing only.

## Files, decisions and limits

- `scripts/{detector_data,prepare_detector_data,finetune_detector,build_kaggle_notebook}.py`, `scripts/__init__.py` and the generated notebook implement the training and export workflow.
- `scripts/evaluate_perception.py` exposes the end-to-end ablation and local OEP box evidence. `scripts/benchmark_pipeline.py` can score a single candidate and streams the clip frames. `tests/test_scripts/` contains the regressions and model smoke, replacing the prior FP16 test.
- Dependencies added to the project: none. The data tools use the standard library and the existing PyYAML/Ultralytics stack. No contract requests.
- The Windows preparation CLI directs full dataset preparation to Kaggle. The COCO8 smoke is the local training path. No candidate weights, images or labels are included in the commits.
- The two presets and the OI overlap sampling rule need an honest external run before any performance conclusion. If OI performance stalls, obtain a Roboflow key and verify a CC BY 4.0 project labels both the phone and person before adding that optional source. If the clip target misses, use the external curves and clip error report to guide a new external-data experiment.
