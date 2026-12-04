# A3 phone detector

**Status: closed as a documented negative result.** Version 1 failed items 1–3. It found one more phone than the paired PyTorch baseline, tied the deployed detector's 4/17 phone result, and missed every labeled phone on `idle.mp4`. The lead closed the experiment without a Version 2 run. Deployment uses `yolov8s_480_int8` and the A2 CLIP region stage.

## Run evidence and future notebook

Version 1's T4 run is retained in the git-ignored `models/finetunes/visionguard-phone-run.zip`. The [generated notebook](../../../notebooks/finetune_detector.ipynb) embeds the revised defaults for a future approved experiment. Those defaults have synthetic coverage. Version 1 supplies the measured detector results.

The ZIP contains the selected run's best and last PyTorch weights, its curve, both trials' epoch curves, the validation selection results, per-class PyTorch comparison, attribution manifest, and the original-label Open Images val/test photos. Each bundled split is capped at 500 images. Fine-tuned Ultralytics weights are AGPL-3.0 derivatives. The lead owns hosting and default-model decisions. [Ultralytics license](https://www.ultralytics.com/license)

## Data and attribution

| Source | Photo license from source metadata | Box license | Target images | Attribution |
|---|---|---|---:|---|
| Open Images V7 train | CC BY 2.0 for photos listed with that license | CC BY 4.0, Google LLC | 783 overlap candidates before license and deduplication, with 175 reserved from fitting | Open Images ID, original Flickr page, title, photographer as supplied, license and download URL |
| Open Images V7 official validation and test | Same as train | CC BY 4.0, Google LLC | 23 validation and 68 test | Same as train |
| Open Images V7 train hold-outs | Same as train | CC BY 4.0, Google LLC | 110 reserved for validation and 65 for test | Same as train, with upstream `source_split=train` and a distinct run split |
| COCO train2017 | Allowlisted individual Flickr licenses. The COCO 2017 annotation catalog identifies CC BY 2.0 entries. | CC BY 4.0, COCO Consortium | 2,200 prepared, 1,800 or 2,200 used | COCO image ID, original Flickr photo page, download URL and per-image license |
| COCO val2017 subset | Same filtering as train2017 | CC BY 4.0, COCO Consortium | up to 500 | Same as train2017 |
| Future COCO retention validation | Same filtering as train2017 | CC BY 4.0, COCO Consortium | 300 reserved before replay selection | Same as train2017, with a separate `coco_val` run split |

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

An OI image qualifies when a human phone box overlaps a human person box. The conversion omits group and depiction boxes and collapses nearly identical same-class boxes. COCO replay round-robins the five target classes and keeps the original annotations for all COCO classes, excluding crowd boxes because the YOLO text format has no crowd flag. Version 1 used a class-wide pseudo-label gate at confidence ≥ 0.50. The revised defaults drop fitting images with person group boxes and merge teacher predictions per instance, keeping human boxes and excluding phone pseudo-labels. Validation, test and COCO use original labels. Incomplete Open Images annotations can make apparent false positives out of unlabeled objects. The overlap test can also select incidental overlaps.

## Version 1 training

| Trial | COCO replay images | Epochs | Layers frozen |
|---|---:|---:|---:|
| 1 | 1,800 | 8 | 10 |
| 2 | 2,200 | 12 | 0 |

Both configurations use the full COCO-80 `yolov8s.pt` head at 480 px, AdamW, batch 16, seed 42, mosaic and translation. This is a joint validation comparison of two presets. Each trial's best epoch comes from Ultralytics validation fitness on OI val. The winner uses phone F1 at confidence 0.25 on that same external validation split. The best validation F1 over 0.25/0.35/0.45 is recorded separately as a confidence candidate. The acceptance comparison uses confidence 0.25 with IoU 0.5 and the operational checks use the existing configured confidence. Per-epoch wall times come from `results.csv` and `run.json`. The under-three-hour target is an estimate pending the Kaggle run.

Version 1 was evaluated as PyTorch weights. The separate COCO8 smoke exercises the bundle reader and OpenVINO INT8 exporter with zero workers in a temporary output directory.

## Acceptance

The deployed base values come from [A2 detector matrix](A2-detector-matrix.md), [A2 perception quality](A2-perception-quality.md), [A2 OEP evaluation](A2-oep-eval.md) and [B2 intelligence quality](B2-intelligence-quality.md). Version 1 is the sole fine-tuned candidate scored on the clips.

| Item | A2/B2 base | A3 target and status |
|---|---|---|
| 1. Official OI held-out phone | Recall 98.65%, precision 89.02% | **Fail.** Version 1 recall 95.95% (−2.70 pp) and precision 68.93% (−20.09 pp) miss the restated −2 pp and −5 pp bounds. INT8 check pending. |
| 2. COCO forgetting | Person 77.74, book 20.35, laptop 62.26, TV 70.79 AP50 | **Fail.** Version 1 loses 8.82 / 3.96 / 9.57 / 9.05 pp respectively. |
| 3. Raw YOLO, clips at 0.5 FPS | A2 deployed INT8 phone 4/17, book 2/11. Paired PyTorch base phone 3/17, book 0/11. | **Fail against A2 target.** Version 1 PyTorch phone 4/17, book 0/11. |
| 4. End-to-end, CLIP on | Idle phone 64%, phone clip 90%, focused phone FP 1.5%, activity 90.6% | Not run: no candidate passed items 1–3. |
| 5. End-to-end, CLIP off | No comparable base in the reports | Not run: no candidate passed items 1–3. |
| 6. OEP at 0.5 FPS | Code 5 phone 73.02%, outside 14.49%, wearcam frequently boxed | Not run: no candidate passed items 1–3. |
| 7. CPU pipeline latency | A2 benchmark 128 ms p95 and 10.5 FPS capacity | Not run: no candidate passed items 1–3. |
| 8. Verification | — | See merge gate results below. |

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

### Future data and implemented training defaults

1. **Collect the deployment view.** The 98.65% base recall on official Open Images and 3/17 on the raw clip frames show that Open Images overlap is a poor primary proxy. Build an independent, consented CC BY 4.0 set with laptop-webcam framing, the phone back held at chest height, and partial crops at the bottom and sides. Vary subjects, phone backs, lighting and hand occlusion. Include phone-free desk frames containing books, laptops, remotes and logos. Label all visible people and phones and the other deployment classes when present. Split by participant or session before cropping or augmentation. The 250-image `personandphone` project lists CC BY 4.0 and has both phone and person labels. One inspected preview matches the chest-height rear view. The three previews have similar framing and backgrounds, so use a licensed and provenance-checked subset as a supplement and establish independent validation with new participants. Keep the existing evaluation clips and OEP held out. [Creative Commons CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [personandphone dataset](https://universe.roboflow.com/person-phone/personandphone) · [Matching preview](https://source.roboflow.com/o3gsla9AwIyceebo5RYj/06t9yyG4TEkl03vL3gO4/thumb.jpg)
2. **Training labels.** The preparation script drops Open Images fitting images with a person `IsGroupOf` box. It leaves the frozen evaluation membership intact. A teacher box at confidence ≥0.50 is eligible even if the class is already present. An IoU ≥0.50 with any human box vetoes the teacher box, and every phone prediction is excluded from pseudo-labels.
3. **Training and retention.** The defaults start from `yolov8s.pt`, retain the full COCO head and 480 px input, freeze the first ten layers, and run six epochs with batch 16. AdamW uses `lr0=0.0005`, `lrf=0.1`, `warmup_epochs=1` and `warmup_bias_lr=0.0`. The preparation script reserves 300 licensed COCO train2017 images for retention, then selects four replay images per accepted Open Images training image. File hash, image ID and Flickr ID checks include the retention split. Each epoch checkpoint must satisfy COCO retention limits relative to the base before its Open Images phone F1 enters checkpoint selection. A run with zero eligible checkpoints stops before scoring the test sets and writes the rejection metrics. A future domain-matched run also needs independent webcam validation.
4. **Budget.** The observed 20–32 s per epoch for roughly 2,600–3,000 images puts a six-epoch T4 fit at about **2–4 minutes**. Allow **10–25 minutes** for a single Kaggle run with dataset preparation and comparisons once licensed and labeled assets are staged. Collection and annotation time are outside that estimate.

## Merge gate results

| Gate | Result |
|---|---|
| Ruff lint, Ruff format and `mypy backend scripts` | Pass after the Windows export fix. |
| Synthetic detector tests | 47 passed, including notebook sync, group exclusion, per-instance pseudo-labels, frozen IDs, data preparation, checkpoint selection, leakage checks, bundle round trips and IR publication order. |
| Full `pytest`, initial run | 213 passed, 4 failed, 1 deselected. Three activity tests used the stale A2 clip cache. The COCO8 smoke initially failed on Windows when moving the already-open IR. |
| Activity clip quality after the cache refresh | 13 passed in the model gate using the B2 cache. The retired, git-ignored `clips.a2-stale` directory was removed. |
| Standalone COCO8 CPU smoke after the fix | 1 passed. It trained one CPU epoch, reopened the bundle, published the INT8 IR, and ran inference from the published path. |
| `pytest -m models --cov=scripts` | 24 passed. |
| Non-model pytest with coverage appended | 203 passed. Together the model and non-model runs passed all 227 default non-camera tests. |

The initial activity failures were medium alerts during the focused spans of `absent.mp4` and `phone.mp4`, and a missing `absent` event in the required window. The standalone CPU smoke verified that publishing the complete IR before opening it resolves the Windows `.bin` file-lock error. Heavy jobs use the shared lock and the lead's 3 GiB preflight.

The 47 offline tests alone clear 90% in each targeted script. Statement coverage from the combined model and non-model runs with `--cov=scripts`:

| Script | Coverage |
|---|---:|
| `finetune_detector.py` | 90.31% |
| `prepare_detector_data.py` | 93.09% |
| `detector_data.py` | 93.13% |
| `build_kaggle_notebook.py` | 96.00% |

The four targeted scripts have 91.91% statement coverage in aggregate. The repository-wide `scripts` total is 65.22%. The combined JSON is saved locally as `models/finetunes/a3-merge-gates/scripts-combined.json`. All heavy-job locks were released.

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

Before each heavy local job, check Docker builds, the production stack, and available RAM. The lead permitted 3 GiB for these merge gates only. Acquire `..\yCiC-wt\HEAVY.lock` atomically with `New-Item -ItemType File -ErrorAction Stop`, identifying A3, the command and the timestamp. Run each command separately and release the lock in `finally`.

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy backend scripts
uv run pytest tests/test_scripts/test_finetune_detector.py -m models --basetemp=models/finetunes/pytest-review-smoke
$env:COVERAGE_FILE = Join-Path (Get-Location) 'models/finetunes/a3-merge-gates/.coverage'
uv run pytest -m models --cov=scripts --basetemp=models/finetunes/pytest-review-models
uv run pytest -m 'not models and not camera' --cov=scripts --cov-append --cov-report=term-missing --cov-report=json:models/finetunes/a3-merge-gates/scripts-combined.json --basetemp=models/finetunes/pytest-review-coverage
```

The isolated COCO8 smoke uses one CPU epoch at 160 px. It partitions COCO8's four validation photos into two calibration and two comparison photos. It checks the archive and INT8 files in its temporary output directory. The tiny fixture provides a toolchain check, and its weights are for local testing only.

## Files, decisions and limits

- `scripts/{detector_data,prepare_detector_data,finetune_detector,build_kaggle_notebook}.py`, `scripts/__init__.py` and the generated notebook implement the training and export workflow.
- `scripts/evaluate_perception.py` exposes the end-to-end ablation and local OEP box evidence. `scripts/benchmark_pipeline.py` can score a single candidate and streams the clip frames. `tests/test_scripts/` contains the regressions and model smoke, replacing the prior FP16 test.
- Dependencies added to the project: none. The data tools use the standard library and the existing PyYAML/Ultralytics stack. No contract requests.
- The Windows preparation CLI directs full dataset preparation to Kaggle. The COCO8 smoke is the local training path. No candidate weights, images or labels are included in the commits.
- The revised defaults address the observed training issues. Their performance on the webcam failure mode remains unmeasured.
