#!/usr/bin/env python3
"""Create per-camera videos from grounded frame images.

Usage:
    python -m scripts.make_episode_video \
        --grounded_dir /path/to/grounded/outputs/grounded \
        --output /path/to/output.mp4 \
        --start_frame 35443 --end_frame 36396 \
        --cameras cam_0 cam_2 \
        --fps 30
"""

import argparse
import os

import cv2


def main():
    parser = argparse.ArgumentParser(
        description="Create videos from grounded frame PNGs",
    )
    parser.add_argument(
        "--grounded_dir", type=str, required=True,
        help="Path to directory containing grounded PNGs (e.g. outputs/grounded)",
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="Output video path (or directory if multiple cameras)",
    )
    parser.add_argument(
        "--start_frame", type=int, required=True,
        help="First frame index (global, 0-based)",
    )
    parser.add_argument(
        "--end_frame", type=int, required=True,
        help="Last frame index (inclusive)",
    )
    parser.add_argument(
        "--cameras", type=str, nargs="+", required=True,
        help="Camera names (e.g. cam_0 cam_2)",
    )
    parser.add_argument(
        "--fps", type=int, default=30,
        help="Video frame rate (default: 30)",
    )
    args = parser.parse_args()

    # If multiple cameras, treat --output as a directory
    if len(args.cameras) > 1:
        os.makedirs(args.output, exist_ok=True)

    for cam in args.cameras:
        if len(args.cameras) > 1:
            out_path = os.path.join(args.output, f"{cam}.mp4")
        else:
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            out_path = args.output

        print(f"Creating {out_path}...")

        # Read first frame to get dimensions
        first_path = os.path.join(
            args.grounded_dir, f"{cam}_frame{args.start_frame:06d}.png",
        )
        first = cv2.imread(first_path)
        if first is None:
            print(f"  ERROR: Could not read {first_path}")
            continue
        h, w = first.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, args.fps, (w, h))
        if not writer.isOpened():
            print(f"  ERROR: Could not open video writer for {out_path}")
            continue

        count = 0
        total = args.end_frame - args.start_frame + 1
        for f in range(args.start_frame, args.end_frame + 1):
            path = os.path.join(args.grounded_dir, f"{cam}_frame{f:06d}.png")
            img = cv2.imread(path)
            if img is not None:
                writer.write(img)
                count += 1

        writer.release()
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(
            f"  Done: {count}/{total} frames, {size_mb:.1f} MB, "
            f"{count / args.fps:.1f}s duration"
        )

    print("\nAll videos created!")


if __name__ == "__main__":
    main()
