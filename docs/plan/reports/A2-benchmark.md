# Perception benchmark, 2026-12-03 23:27 MST

Source `data/sample_videos/focused.mp4`, 60 s per backend, target 5 FPS.

## auto

Model `yolov8s_480_int8_openvino_model`. Input 960 × 540.

Warm-up frame took 3629.5 ms, measured separately.

Processed 474 frames in 45.22 s (10.48 FPS). Dropped 2382 source frames.

Process CPU averaged 251.0% (one logical CPU = 100%). Peak sampled RSS was 1042.8 MiB.

| Stage | p50 ms | p95 ms | Max ms |
| --- | ---: | ---: | ---: |
| pose | 65.59 | 93.10 | 122.96 |
| face | 23.97 | 36.58 | 54.32 |
| objects | 22.37 | 125.26 | 174.17 |
| fusion | 0.21 | 0.44 | 0.98 |
| total | 75.60 | 128.21 | 176.97 |
