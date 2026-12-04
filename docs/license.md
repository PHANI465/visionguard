# License

VisionGuard is licensed under the **GNU Affero General Public License, version
3**. The full text is at the bottom of this page and in `LICENSE` at the
repository root.

## Why AGPL, and not something more permissive

This was not a preference. Object detection uses [Ultralytics
YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0, and
VisionGuard links against it. A work that links AGPL code is itself subject to
the AGPL, so the licence of the whole project is decided by that one dependency.

The rest of the stack is permissive and does not constrain anything:

| Component | Licence |
|---|---|
| Ultralytics YOLO — object detection | **AGPL-3.0** |
| MediaPipe Tasks — pose and face landmarks | Apache-2.0 |
| OpenVINO — inference runtime | Apache-2.0 |
| CLIP ViT-B/32 ONNX weights — region recognition | MIT ([Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32)) |
| ONNX Runtime — CLIP inference | MIT |
| FastAPI, Starlette, Pydantic, SQLAlchemy, Celery | MIT / BSD |
| React, TypeScript, Vite, TanStack Query, Recharts | MIT |
| Postgres, Redis, nginx | PostgreSQL / BSD-3 / BSD-2 |

## What the AGPL means for you

**Using it as-is, or internally.** Nothing to do. Run it, modify it, deploy it
inside your organisation.

**Open-source or portfolio use.** Nothing to do. Keep the licence and the
copyright notice.

**Offering it over a network as part of a closed product.** This is the case the
AGPL is specifically about. Section 13 requires that users interacting with the
software over a network be offered the corresponding source of *your* modified
version. If you cannot publish that source, you cannot deploy VisionGuard as it
stands.

!!! warning "This page is not legal advice"
    If the distinction above matters commercially to you, have a lawyer read the
    licence rather than this summary.

## Removing the AGPL dependency

If you need a permissive licence, the obligation comes from exactly one place and
can be removed from exactly one place. There are two routes:

1. **Buy an [Ultralytics enterprise licence](https://www.ultralytics.com/license).**
   Nothing in the code changes.
2. **Replace the detector.** The perceptor takes an `object_factory` that must
   produce anything satisfying the `Detector[ObjectsResult]` protocol in
   `backend/perception/perceptor.py`, so a detector written directly against
   `openvino.runtime` or `onnxruntime` drops in without touching the pipeline,
   the fusion stage or the rules.

   Two things to know before starting. First,
   `backend/objects/detector.py` imports Ultralytics on **every** backend path
   today, OpenVINO included — it uses the `YOLO` wrapper to load the exported IR
   — so the dependency survives until that file is replaced, not merely until you
   switch `OBJECT_BACKEND`. Second, the model *weights* carry their own terms: an
   IR exported from a YOLOv8 checkpoint is a derivative of an AGPL-licensed
   model, so a clean replacement means different weights too, not just different
   loading code.

Also note that `scripts/export_openvino.py` and `scripts/finetune_detector.py`
use Ultralytics for export and training. Those run offline, before deployment,
and the AGPL's network clause does not reach a build-time tool — but they would
need replacing as well if you want the package out of the repository entirely.

## Attribution in the source tree

Keep `LICENSE` and this page intact in any redistribution. If you modify
VisionGuard, the AGPL asks you to mark the files you changed with a notice and a
date — `git` history satisfies the spirit of this, but a notice in the file is
what the licence actually asks for.

## Full licence text

```text
--8<-- "LICENSE"
```
