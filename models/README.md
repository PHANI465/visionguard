# Perception model weights

Prepare and verify the weights with `uv run python scripts/download_models.py`.
Use `--only pose`, `--only face`, `--only hands`, `--only audio`, or `--only objects` for one
model family.

* Google MediaPipe Pose Landmarker lite, full and heavy, float16 revision 1.
  [Source and model cards](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models)
* Google MediaPipe Face Landmarker, float16 revision 1.
  [Source and model cards](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker#models)
* Google MediaPipe Hand Landmarker, float16 revision 1.
  [Source and model cards](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models)
* Hand gestures: `hand_gestures.npz` is trained here, not downloaded:
  `uv run python scripts/train_gestures.py` (HaGRIDv2 landmarks, CC BY-SA 4.0,
  [hukenovs/hagrid](https://github.com/hukenovs/hagrid)). Without it the joint-angle rules run.
* YAMNet sound classifier (AudioSet, 521 classes), float32 revision 1, for sound monitoring.
  [Source and model card](https://ai.google.dev/edge/mediapipe/solutions/audio/audio_classifier#models)
* MediaPipe software uses Apache-2.0.
  [License](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE).
  See the upstream model cards for the individual components.
* Truncated phone and book recognition uses frozen CLIP ViT-B/32 text and image encoders.
  [MIT-licensed ONNX weights](https://huggingface.co/Xenova/clip-vit-base-patch32).
* Ultralytics YOLOv8s, 480 px INT8 OpenVINO, calibrated on COCO128. YOLOv8n remains available.
  The script derives ONNX and OpenVINO files from the same weights.
  [Original weights](https://github.com/ultralytics/assets/releases/tag/v8.3.0).
  [Ultralytics AGPL-3.0 and enterprise licenses](https://www.ultralytics.com/license).
