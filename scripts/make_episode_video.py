#!/usr/bin/env python3
"""Create per-camera videos from grounded frame images for a specific episode."""

import cv2
import os
import sys

grounded_dir = "/media/synthrails/New Volume/grab-things-merged-grounded/grounded"
output_dir = "/home/synthrails/grounded_vla_training/outputs"
start_frame = 35443
end_frame = 36396
fps = 30
cameras = ["camera1", "camera2", "camera3"]

os.makedirs(output_dir, exist_ok=True)

for cam in cameras:
    out_path = os.path.join(output_dir, f"ep87_snack_{cam}.mp4")
    print(f"Creating {out_path}...", flush=True)

    # Read first frame to get dimensions
    first_path = os.path.join(grounded_dir, f"{cam}_frame{start_frame:06d}.png")
    first = cv2.imread(first_path)
    if first is None:
        print(f"  ERROR: Could not read {first_path}", flush=True)
        continue
    h, w = first.shape[:2]
    print(f"  Resolution: {w}x{h}", flush=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    if not writer.isOpened():
        print(f"  ERROR: Could not open video writer for {out_path}", flush=True)
        continue

    count = 0
    for f in range(start_frame, end_frame + 1):
        path = os.path.join(grounded_dir, f"{cam}_frame{f:06d}.png")
        img = cv2.imread(path)
        if img is not None:
            writer.write(img)
            count += 1
        if count % 200 == 0 and count > 0:
            print(f"  {cam}: {count}/{end_frame - start_frame + 1} frames", flush=True)

    writer.release()
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"  Done: {count} frames, {size_mb:.1f} MB, {count/fps:.1f}s duration", flush=True)

print("\nAll videos created!", flush=True)
