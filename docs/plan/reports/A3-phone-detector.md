# A3 phone detector

**Status: Version 1 reviewed. Version 2 on hold for lead decision.** Version 1 failed the official Open Images and COCO gates. The paired clip run found 4/17 phones and 0/11 books. The local COCO8 smoke, model suite and coverage gate remain pending.

## Kaggle handoff

The [generated Version 2 notebook](../../../notebooks/finetune_detector.ipynb) implements the earlier split expansion. The training changes proposed below await the lead's decision. Version 1's T4 run is available locally as `models/finetunes/visionguard-phone-run.zip`.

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

The preparation and fitting paths assert pairwise disjointness by image ID, Flickr ID and file SHA-256. They reject missing frozen IDs and validate the official subset sizes. Version 1's Open Images scores use its bundled official subsets. Version 2 separates official, expanded and reserved test metrics. Precision and AP50 for the reserved and expanded sets are indicative because OI train boxes are incomplete. Open Images item 1 now uses the official test subset as a do-no-harm check. Items 3 and 4 measure improvement on the target clips.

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

The deployed base values come from [A2 detector matrix](A2-detector-matrix.md), [A2 perception quality](A2-perception-quality.md), [A2 OEP evaluation](A2-oep-eval.md) and [B2 intelligence quality](B2-intelligence-quality.md). Version 1 is the sole fine-tuned candidate scored on the clips.

| Item | A2/B2 base | A3 target and status |
|---|---|---|
| 1. Official OI held-out phone | Recall 98.65%, precision 89.02% | **Fail.** Version 1 recall 95.95% (−2.70 pp) and precision 68.93% (−20.09 pp) miss the restated −2 pp and −5 pp bounds. INT8 check pending. |
| 2. COCO forgetting | Person 77.74, book 20.35, laptop 62.26, TV 70.79 AP50 | **Fail.** Version 1 loses 8.82 / 3.96 / 9.57 / 9.05 pp respectively. |
| 3. Raw YOLO, clips at 0.5 FPS | A2 deployed INT8 phone 4/17, book 2/11. Paired PyTorch base phone 3/17, book 0/11. | **Fail against A2 target.** Version 1 PyTorch phone 4/17, book 0/11. |
| 4. End-to-end, CLIP on | Idle phone 64%, phone clip 90%, focused phone FP 1.5%, activity 90.6% | Idle ≥75%, phone ≥90%, FP ≤1.5%, activity ≥90.6%. All other A2 signals and B2 alert checks must pass. Pending. |
| 5. End-to-end, CLIP off | No comparable base in the reports | Repeat item 4 through the lead's activity and alert evaluator with CLIP disabled. Pending. |
| 6. OEP at 0.5 FPS | Code 5 phone 73.02%, outside 14.49%, wearcam frequently boxed | Code 5 ≥73%, outside ≤14.5%. Inspect raw phone boxes on sampled outside-interval frames for wearcam errors. Pending. |
| 7. CPU pipeline latency | A2 benchmark 128 ms p95 and 10.5 FPS capacity | p95 ≤150 ms, ≥4.8 FPS. Pending. |
| 8. Verification | — | Ruff lint/format, mypy and 28 synthetic tests passed, including notebook sync and split leakage by each identity. COCO8 CPU ZIP/export/install smoke, full pytest, model pytest, and owned-package coverage ≥90% are pending. |

## Version 1 diagnosis

The single paired Item 3 run compared the ZIP's `best.pt` with the exact pretrained weights identified in `run.json`. Both models processed the same 248 frames across eight clips at 0.5 FPS using the A2 YOLO/ByteTrack path, 480 px input and 0.35 confidence. The run used raw detector outputs with the region stage and fusion bypassed. Version 1 added one hit near 38 s in `phone.mp4`. Both models missed every labeled phone frame in `idle.mp4`. The run started with 3.198 GiB free under the lead's exception, and the lock was released. Frame results and the ZIP audit are in `models/finetunes/a3-v1-clip-matrix.json` and `models/finetunes/a3-v1-training-audit.json`.

| COCO class | Base AP50 | V1 AP50 | Change (pp) |
|---|---:|---:|---:|
| Person | 77.74 | 68.92 | −8.82 |
| Cell phone | 45.28 | 27.32 | −17.96 |
| Book | 20.35 | 16.39 | −3.96 |
| Laptop | 62.26 | 52.69 | −9.57 |
| TV | 70.79 | 61.73 | −9.05 |

- **Group labels.** Membership in an Open Images person group does not produce individual boxes. The training conversion drops the group rectangle without an ignore region. Ten selected Open Images images contained ten non-depiction person group boxes. All ten images kept an individual human person box elsewhere or inside the group. The class-wide pseudo-label rule then added zero person boxes to them. Any unboxed people in those images can be treated as background. Ten affected images explain a concrete label error. The artifacts cannot isolate its effect on the COCO drop. [Open Images box format](https://storage.googleapis.com/openimages/web/download_v7.html#format)
- **Partial labels.** Any instance label suppresses every pseudo-label of that class in the image. This happened for person in **783/783** Open Images training images, laptop in **14/783**, and TV in **1/783**. The independent phone exclusion applied in **783/783** images. Open Images had zero human book boxes in the selected training images, so book remained eligible everywhere. The manifest records accepted boxes, so it cannot quantify how many real instances this rule suppressed. No person or phone pseudo-boxes were added.
- **Optimizer.** The selected checkpoint records explicit AdamW with `lr0=0.01`, `lrf=0.01`, three warm-up epochs, and `warmup_bias_lr=0.1`. The bias group ended epoch 1 at **0.07019** and epoch 2 at **0.03936**. The weight groups reached **0.00751** at the end of epoch 3. This schedule could substantially move the unfrozen detector even with the first ten layers frozen. The ZIP does not establish how much each contributor caused the observed forgetting.
- **Replay.** Trial 1 used **1,800 COCO + 783 Open Images** images, or **69.7% COCO** and **2.30:1** replay by image. The selected replay still supplied 4,253 person, 2,254 book, 671 phone, 553 laptop and 600 TV boxes. Trial 2 used 2,200 COCO + 783 Open Images images, but also unfroze the backbone and ran for 12 epochs. Its lower validation F1 cannot isolate the effect of extra replay.

The manifest records **460 pseudo-boxes across 260 of 783 Open Images training images**. The table lists all positive counts and includes person and cell phone for reference. All remaining classes had zero pseudo-boxes. COCO replay used original annotations.

| Class | Boxes | Class | Boxes | Class | Boxes | Class | Boxes |
|---|---:|---|---:|---|---:|---|---:|
| airplane | 1 | car | 29 | fork | 1 | sports ball | 1 |
| backpack | 2 | cat | 1 | frisbee | 2 | surfboard | 1 |
| banana | 1 | chair | 99 | handbag | 11 | teddy bear | 3 |
| bed | 1 | clock | 4 | horse | 1 | tie | 27 |
| bench | 1 | couch | 6 | keyboard | 1 | toilet | 2 |
| bicycle | 1 | cup | 51 | laptop | 37 | toothbrush | 1 |
| bird | 5 | dining table | 25 | microwave | 1 | train | 1 |
| book | 8 | dog | 3 | motorcycle | 1 | truck | 1 |
| bottle | 30 | donut | 6 | oven | 6 | TV | 33 |
| bowl | 8 | person | 0 | potted plant | 4 | vase | 1 |
| cake | 3 | cell phone | 0 | refrigerator | 1 | wine glass | 14 |
| remote | 23 | spoon | 1 | | | | |

The selected trial's official validation curve and final learning rates per epoch, from the ZIP's `results.csv`, are below. Trial 1 took 163 s, and trial 2 took 388 s on the T4.

| Epoch | Wall seconds | Val AP50 | Val AP50:95 | Bias LR | Other groups LR |
|---:|---:|---:|---:|---:|---:|
| 1 | 23.4 | 58.83 | 32.03 | 0.070185 | 0.003313 |
| 2 | 20.8 | 59.37 | 35.30 | 0.039363 | 0.005824 |
| 3 | 19.9 | 65.09 | 41.91 | 0.007715 | 0.007510 |
| 4 | 19.9 | 66.60 | 43.18 | 0.006288 | 0.006288 |
| 5 | 19.9 | 63.15 | 42.73 | 0.005050 | 0.005050 |
| 6 | 19.8 | 74.99 | 44.24 | 0.003813 | 0.003813 |
| 7 | 19.9 | 74.28 | 49.13 | 0.002575 | 0.002575 |
| 8 | 19.8 | 74.83 | 50.84 | 0.001338 | 0.001338 |

### Proposed Version 2 recipe

1. **Collect the deployment view.** The 98.65% base recall on official Open Images and 3/17 on the raw clip frames show that Open Images overlap is a poor primary proxy. Build an independent, consented CC BY 4.0 set with laptop-webcam framing, the phone back held at chest height, and partial crops at the bottom and sides. Vary subjects, phone backs, lighting and hand occlusion. Include phone-free desk frames containing books, laptops, remotes and logos. Label all visible people and phones and the other deployment classes when present. Split by participant or session before cropping or augmentation. The 250-image `personandphone` project lists CC BY 4.0 and has both phone and person labels. One inspected preview matches the chest-height rear view. The three previews have similar framing and backgrounds, so use a licensed and provenance-checked subset as a supplement and establish independent validation with new participants. Keep the existing evaluation clips and OEP held out. [Creative Commons CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [personandphone dataset](https://universe.roboflow.com/person-phone/personandphone) · [Matching preview](https://source.roboflow.com/o3gsla9AwIyceebo5RYj/06t9yyG4TEkl03vL3gO4/thumb.jpg)
2. **Fix incomplete labels before fitting.** If any Open Images training examples are retained, drop person-group images at the first pass. For partially annotated non-phone classes, compare high-confidence base predictions with human boxes by instance and audit unmatched candidates. Preserve human boxes and add only reviewed missing instances. Keep phone supervision human-labeled. Record the group exclusions and per-class additions in the manifest.
3. **Constrain the fine-tune.** Start again from `yolov8s.pt`, retain the full COCO head and 480 px input, freeze the first ten layers, and use six epochs with batch 16. Set AdamW `lr0=0.0005`, `lrf=0.1`, `warmup_epochs=1` and `warmup_bias_lr=0.0`. For up to 600 targeted train images use about 2,400 licensed COCO replay images, about **4:1** at 600. Include dedicated replay coverage for person, phone, book, laptop and TV. Use a disjoint slice of licensed COCO train for retention checks during checkpoint selection. Select using the independent webcam validation data within that retention constraint. Evaluate the chosen checkpoint on official Open Images and COCO val2017 before the one-time clip and end-to-end checks.
4. **Budget.** The observed 20–32 s per epoch for roughly 2,600–3,000 images puts a six-epoch T4 fit at about **2–4 minutes**. Allow **10–25 minutes** for a single Kaggle run with dataset preparation and comparisons once licensed and labeled assets are staged. Collection and annotation time are outside that estimate.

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
