#!/usr/bin/env python3
"""
yolo_picamera3.py

Detect with Ultralytics YOLO using Raspberry Pi Camera Module 3 on camera0 (Picamera2).

Usage examples:
  python3 yolo_picamera3.py --model yolov8n.pt
  python3 yolo_picamera3.py --model runs/detect/weights/best.pt --resolution 1280x720
"""

import argparse
import time
import sys
import os

import cv2
import numpy as np
from ultralytics import YOLO

# ------------ args ------------
parser = argparse.ArgumentParser(description="YOLO detection using Picamera2 (Camera Module 3 on camera0)")
parser.add_argument("--model", required=True, help="Path to YOLO model file (example: yolov8n.pt or yolov8n.onnx)")
parser.add_argument("--resolution", default="640x480", help="WxH resolution (example: 640x480). Default: 640x480")
parser.add_argument("--thresh", type=float, default=0.4, help="Confidence threshold for display")
parser.add_argument("--no-display", action="store_true", help="Run without opening an on-screen window")
args = parser.parse_args()

# parse resolution
try:
    W, H = (int(x) for x in args.resolution.split("x"))
except Exception:
    print("Invalid --resolution format. Use WIDTHxHEIGHT like 640x480")
    sys.exit(1)

# check model file
if not os.path.exists(args.model):
    print(f"ERROR: model file not found: {args.model}")
    sys.exit(1)

# ------------ initialize model ------------
model = YOLO(args.model, task="detect")  # keeps default device selection
labels = model.names if hasattr(model, "names") else {}

# ------------ initialize Picamera2 ------------
try:
    from picamera2 import Picamera2
    # create a camera instance and configure for video (RGB888)
    picam = Picamera2()
    config = picam.create_video_configuration(main={"format": "RGB888", "size": (W, H)})
    picam.configure(config)
    picam.start()
    using_picamera = True
except Exception as e:
    print("Failed to initialize Picamera2. Error:")
    print(e)
    # Give targeted hint for common numpy/simplejpeg ABI errors
    if "numpy.dtype size changed" in str(e) or "binary incompatibility" in str(e) or "simplejpeg" in str(e):
        print("\nCommon cause: binary incompatibility between NumPy and compiled extensions (simplejpeg).")
        print("Make sure you're using Python 3.11 with a matching NumPy (<=1.26.x) or run with system Python.")
        print("If you're using a venv, create it with python3.11 and install numpy==1.26.4, or run without venv.")
    sys.exit(1)

# color palette
palette = [
    (164,120,87),(68,148,228),(93,97,209),(178,182,133),(88,159,106),
    (96,202,231),(159,124,168),(169,162,241),(98,118,150),(172,176,184)
]

# basic loop
fps_smooth = 0.0
alpha = 0.9
frame_count = 0
try:
    while True:
        t0 = time.perf_counter()

        # capture_array returns an RGB image (because we requested RGB888).
        rgb = picam.capture_array()
        if rgb is None:
            print("Warning: got empty frame from camera")
            continue

        # convert to BGR for OpenCV / Ultralytics expecting cv2 images
        frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # run inference (Ultralytics accepts a numpy image)
        results = model(frame, verbose=False)

        # results[0].boxes may be empty
        boxes = results[0].boxes

        # draw boxes if any
        if boxes is not None and len(boxes) > 0:
            # boxes.xyxy, boxes.conf, boxes.cls are tensors — convert to numpy
            xyxy = boxes.xyxy.cpu().numpy()  # N x 4
            confs = boxes.conf.cpu().numpy()  # N
            cls_ids = boxes.cls.cpu().numpy().astype(int)  # N

            for (x1, y1, x2, y2), conf, cls in zip(xyxy, confs, cls_ids):
                if conf < args.thresh:
                    continue
                x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
                color = palette[cls % len(palette)]
                cv2.rectangle(frame, (x1i, y1i), (x2i, y2i), color, 2)
                label = f"{labels.get(cls, str(cls))}: {int(conf * 100)}%"
                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                ty = max(y1i, th + 6)
                cv2.rectangle(frame, (x1i, ty - th - 6), (x1i + tw, ty + baseline - 6), color, cv2.FILLED)
                cv2.putText(frame, label, (x1i, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # FPS computation (smoothed)
        t1 = time.perf_counter()
        fps = 1.0 / (t1 - t0) if (t1 - t0) > 0 else 0.0
        fps_smooth = alpha * fps_smooth + (1 - alpha) * fps if fps_smooth else fps

        # overlays
        cv2.putText(frame, f"FPS: {fps_smooth:.2f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f"Resolution: {W}x{H}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if not args.no_display:
            cv2.imshow("YOLO Picamera3", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

        frame_count += 1

except KeyboardInterrupt:
    print("\nInterrupted by user")

finally:
    picam.stop()
    cv2.destroyAllWindows()
    print(f"Processed {frame_count} frames")
