#!/usr/bin/env python3
"""
YOLO detection using Raspberry Pi Camera Module 3 (camera0) without requiring NumPy 1.26
"""

import argparse
import time
import sys
import os

import cv2
from ultralytics import YOLO

# ---------- Args ----------
parser = argparse.ArgumentParser(description="YOLO detection using Picamera2 (Camera Module 3)")
parser.add_argument("--model", required=True, help="Path to YOLO model file")
parser.add_argument("--resolution", default="640x480", help="WxH resolution, default 640x480")
parser.add_argument("--thresh", type=float, default=0.4, help="Confidence threshold")
parser.add_argument("--no-display", action="store_true", help="Do not open a display window")
args = parser.parse_args()

# parse resolution
try:
    W, H = map(int, args.resolution.split("x"))
except Exception:
    print("Invalid resolution format. Use WIDTHxHEIGHT like 640x480")
    sys.exit(1)

# check model file
if not os.path.exists(args.model):
    print(f"Model file not found: {args.model}")
    sys.exit(1)

# ---------- Load model ----------
model = YOLO(args.model, task="detect")
labels = model.names if hasattr(model, "names") else {}

# ---------- Initialize Picamera2 ----------
try:
    from picamera2 import Picamera2
    picam = Picamera2()
    config = picam.create_video_configuration(main={"format": "RGB888", "size": (W, H)})
    picam.configure(config)
    picam.start()
except Exception as e:
    print("Failed to initialize Picamera2:", e)
    if "numpy.dtype size changed" in str(e) or "simplejpeg" in str(e):
        print("Hint: avoid NumPy 2.x with Picamera2, use system Python 3.11.")
    sys.exit(1)

# color palette
palette = [
    (164,120,87),(68,148,228),(93,97,209),(178,182,133),(88,159,106),
    (96,202,231),(159,124,168),(169,162,241),(98,118,150),(172,176,184)
]

# ---------- Main loop ----------
fps_smooth = 0.0
alpha = 0.9
frame_count = 0

try:
    while True:
        t0 = time.perf_counter()

        # Capture frame (RGB)
        frame_rgb = picam.capture_array()
        if frame_rgb is None:
            continue

        # Convert to BGR for OpenCV
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        # YOLO inference
        results = model(frame, verbose=False)
        boxes = results[0].boxes

        # Draw boxes
        if boxes is not None and len(boxes) > 0:
            for i in range(len(boxes)):
                box = boxes[i]
                conf = float(box.conf.item())
                if conf < args.thresh:
                    continue
                cls = int(box.cls.item())
                x1, y1, x2, y2 = map(int, box.xyxy.tolist()[0])  # No numpy
                color = palette[cls % len(palette)]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"{labels.get(cls, str(cls))}: {int(conf*100)}%"
                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                ty = max(y1, th + 6)
                cv2.rectangle(frame, (x1, ty-th-6), (x1+tw, ty+baseline-6), color, cv2.FILLED)
                cv2.putText(frame, label, (x1, ty-3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

        # FPS
        t1 = time.perf_counter()
        fps = 1.0/(t1-t0) if (t1-t0)>0 else 0
        fps_smooth = alpha*fps_smooth + (1-alpha)*fps if fps_smooth else fps
        cv2.putText(frame, f"FPS: {fps_smooth:.2f}", (10,20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

        if not args.no_display:
            cv2.imshow("YOLO Picamera3", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_count += 1

except KeyboardInterrupt:
    print("\nInterrupted by user")

finally:
    picam.stop()
    cv2.destroyAllWindows()
    print(f"Processed {frame_count} frames")
