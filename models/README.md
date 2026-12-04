# Perception model weights

Run `uv run python scripts/download_models.py` from the worktree. Add `--only pose`, `--only face`, or `--only objects` to prepare one family. Existing models are loaded and checked. CPU exports use the configured object image size.

| Files | Publisher and source | License information |
| --- | --- | --- |
| `pose_landmarker_{lite,full,heavy}.task` | Google MediaPipe [Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models), float16 revision 1 | [MediaPipe Apache-2.0 license](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE), see model cards on the publisher page for asset terms |
| `face_landmarker.task` | Google MediaPipe [Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker#models), float16 revision 1 | [MediaPipe Apache-2.0 license](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE), see component model cards on the publisher page |
| `yolov8n.pt`, `yolov8n.onnx`, `yolov8n_openvino_model/` | Ultralytics [v8.3.0 assets](https://github.com/ultralytics/assets/releases/tag/v8.3.0), COCO pretrained, ONNX and OpenVINO exports built locally | [Ultralytics AGPL-3.0 or enterprise license](https://www.ultralytics.com/license) |
