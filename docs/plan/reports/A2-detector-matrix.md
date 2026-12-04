# CPU detector comparison

All labeled clips, uniformly sampled at 0.5 FPS. Raw YOLO class recall precedes any secondary recognition. Latency includes all concurrent branches. One initialization frame per clip is excluded from latency only.

| Model | Input | Precision | Phone recall | Book recall | Total p95 ms | Object p95 ms |
|---|---:|---|---:|---:|---:|---:|
| yolov8n | 480 | fp16 | 3/17 | 0/11 | 150.30 | 113.11 |
| yolov8n | 480 | int8 | 2/17 | 0/11 | 161.58 | 134.82 |
| yolov8n | 640 | fp16 | 3/17 | 0/11 | 203.53 | 195.01 |
| yolov8n | 640 | int8 | 3/17 | 0/11 | 382.79 | 373.85 |
| yolov8s | 480 | fp16 | 3/17 | 2/11 | 336.83 | 321.10 |
| yolov8s | 480 | int8 | 4/17 | 2/11 | 145.80 | 126.50 |
| yolov8s | 640 | fp16 | 3/17 | 2/11 | 267.37 | 261.56 |
| yolov8s | 640 | int8 | 3/17 | 3/11 | 221.13 | 207.67 |
| yolo11n | 480 | fp16 | 3/17 | 0/11 | 147.16 | 117.85 |
| yolo11n | 480 | int8 | 3/17 | 0/11 | 166.54 | 107.96 |
| yolo11n | 640 | fp16 | 3/17 | 0/11 | 291.45 | 276.23 |
| yolo11n | 640 | int8 | 3/17 | 0/11 | 188.86 | 182.23 |
| yolo11s | 480 | fp16 | 3/17 | 2/11 | 183.03 | 177.71 |
| yolo11s | 480 | int8 | 3/17 | 2/11 | 143.94 | 137.57 |
| yolo11s | 640 | fp16 | 3/17 | 0/11 | 416.21 | 407.91 |
