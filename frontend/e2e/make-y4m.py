"""Convert the first seconds of a sample clip to a small .y4m for Chromium's
fake camera (--use-file-for-fake-video-capture). Falls back to synthetic
moving frames if OpenCV cannot read the clip. Run by e2e/global-setup.ts."""

import sys
from pathlib import Path

import cv2
import numpy as np

out_path = Path(sys.argv[1])
clip = Path(sys.argv[2])
out_path.parent.mkdir(parents=True, exist_ok=True)

WIDTH, HEIGHT, FPS, SECONDS = 640, 360, 15, 12

frames: list[np.ndarray] = []
cap = cv2.VideoCapture(str(clip))
src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
step = max(1, round(src_fps / FPS))
idx = 0
while len(frames) < FPS * SECONDS:
    ok, frame = cap.read()
    if not ok:
        break
    if idx % step == 0:
        frames.append(cv2.resize(frame, (WIDTH, HEIGHT)))
    idx += 1
cap.release()

if len(frames) < FPS * 2:  # clip unreadable: synthetic moving subject block
    frames = []
    for i in range(FPS * SECONDS):
        img = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
        x = 40 + (i * 4) % (WIDTH - 220)
        cv2.rectangle(img, (x, 90), (x + 140, 330), (210, 210, 210), -1)
        cv2.circle(img, (x + 70, 60), 28, (220, 220, 220), -1)
        frames.append(img)

with out_path.open("wb") as f:
    f.write(f"YUV4MPEG2 W{WIDTH} H{HEIGHT} F{FPS}:1 Ip A1:1 C420jpeg\n".encode())
    for frame in frames:
        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420)
        f.write(b"FRAME\n")
        f.write(yuv.tobytes())
print(f"wrote {len(frames)} frames to {out_path}")
