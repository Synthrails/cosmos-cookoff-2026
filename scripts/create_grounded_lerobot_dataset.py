#!/usr/bin/env python3
"""Convert grounded PNGs + original parquet data into a LeRobot v3.0 image dataset.

Reads the grounded observations (colorized masked depth PNGs from the
Cosmos Reason 2 -> SAM3 -> DA3 pipeline) and combines them with the original
dataset's state/action data to produce a self-contained LeRobot dataset
suitable for policy training.

Stale-frame fill strategy:
- For each camera independently, tracks the last successfully processed PNG
- Missing/failed frames reuse the last good frame (at most ~33ms stale at 30fps)
- Episode boundaries reset the tracker; black placeholder if first frame is missing

Usage:
    python -m scripts.create_grounded_lerobot_dataset \
        --dataset_dir /path/to/original/lerobot/dataset \
        --grounded_dir /path/to/grounded/outputs \
        --output_dir /path/to/output \
        --repo_id my-grounded-dataset \
        --cameras cam_0 cam_2 \
        --joint_range 8 16
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from lerobot.datasets.lerobot_dataset import LeRobotDataset

IMG_H, IMG_W = None, None  # detected from first successful grounded image


def load_tasks(dataset_dir: Path) -> dict[int, str]:
    """Load task_index -> task_description mapping (v2.0 jsonl or v3.0 parquet)."""
    tasks_parquet = dataset_dir / "meta" / "tasks.parquet"
    tasks_jsonl = dataset_dir / "meta" / "tasks.jsonl"
    if tasks_parquet.exists():
        tasks_df = pd.read_parquet(tasks_parquet)
        return {int(row["task_index"]): desc for desc, row in tasks_df.iterrows()}
    elif tasks_jsonl.exists():
        tasks = {}
        with open(tasks_jsonl) as f:
            for line in f:
                entry = json.loads(line)
                tasks[int(entry["task_index"])] = entry["task"]
        return tasks
    else:
        raise FileNotFoundError(f"No tasks file found in {dataset_dir / 'meta'}")


def load_data(dataset_dir: Path) -> pd.DataFrame:
    """Load the main data parquet(s) — v3.0 single file or v2.0 per-episode."""
    v3_path = dataset_dir / "data" / "chunk-000" / "file-000.parquet"
    if v3_path.exists():
        return pd.read_parquet(v3_path)
    # v2.0: concatenate per-episode parquets
    chunk_dir = dataset_dir / "data" / "chunk-000"
    parquets = sorted(chunk_dir.glob("episode_*.parquet"))
    if parquets:
        return pd.concat([pd.read_parquet(p) for p in parquets], ignore_index=True)
    raise FileNotFoundError(f"No data parquets found in {chunk_dir}")


def get_grounded_image(
    global_index: int,
    camera: str,
    grounded_dir: Path,
) -> np.ndarray | None:
    """Try to load a successfully grounded PNG. Returns None on failure."""
    png_path = grounded_dir / "grounded" / f"{camera}_frame{global_index:06d}.png"
    meta_path = grounded_dir / "meta" / f"{camera}_frame{global_index:06d}.json"

    if not png_path.exists():
        return None

    # Check meta for success status
    if meta_path.exists():
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            if not meta.get("success", False):
                return None
        except (json.JSONDecodeError, OSError):
            return None

    try:
        img = np.array(Image.open(png_path).convert("RGB"))
        if img.ndim == 3 and img.shape[2] == 3:
            return img
        return None
    except (OSError, ValueError):
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Convert grounded PNGs + original parquet into a LeRobot dataset",
    )
    parser.add_argument(
        "--dataset_dir", type=str, required=True,
        help="Path to the original LeRobot dataset directory",
    )
    parser.add_argument(
        "--grounded_dir", type=str, required=True,
        help="Path to the grounded pipeline output directory (contains grounded/, depth_raw/, meta/)",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Root directory for the output LeRobot dataset",
    )
    parser.add_argument(
        "--repo_id", type=str, required=True,
        help="LeRobot repo ID for the output dataset",
    )
    parser.add_argument(
        "--cameras", type=str, nargs="+", required=True,
        help="Short camera names to include (e.g. cam_0 cam_2)",
    )
    parser.add_argument(
        "--joint_range", type=int, nargs=2, default=None, metavar=("START", "END"),
        help="Joint index range to keep (e.g. 8 16 for joints 8-15). Default: all joints.",
    )
    parser.add_argument(
        "--skip_tasks", type=str, nargs="*", default=[],
        help="Task descriptions to exclude (exact match)",
    )
    parser.add_argument(
        "--fps", type=int, default=30,
        help="Dataset FPS (default: 30)",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    grounded_dir = Path(args.grounded_dir)
    output_dir = Path(args.output_dir)
    cameras = args.cameras
    skip_tasks = set(args.skip_tasks)

    if args.joint_range is not None:
        joint_slice = slice(args.joint_range[0], args.joint_range[1])
        num_joints = args.joint_range[1] - args.joint_range[0]
    else:
        joint_slice = slice(None)
        num_joints = None  # determined from data

    print("Loading original dataset...")
    data_df = load_data(dataset_dir)
    tasks = load_tasks(dataset_dir)

    total_frames = len(data_df)
    num_episodes = data_df["episode_index"].nunique()
    print(f"  {total_frames} frames, {num_episodes} episodes, {len(tasks)} tasks")
    for idx, desc in sorted(tasks.items()):
        skip_tag = " [SKIP]" if desc in skip_tasks else ""
        print(f"    Task {idx}: {desc}{skip_tag}")

    # Filter out excluded tasks
    skip_task_indices = {idx for idx, desc in tasks.items() if desc in skip_tasks}
    if skip_task_indices:
        before = len(data_df)
        data_df = data_df[~data_df["task_index"].isin(skip_task_indices)].reset_index(drop=True)
        after = len(data_df)
        skipped_eps = num_episodes - data_df["episode_index"].nunique()
        print(f"\n  Filtered: {before - after} frames, {skipped_eps} episodes removed")
        print(f"  Remaining: {after} frames, {data_df['episode_index'].nunique()} episodes")

    # Pre-extract columns for fast iteration
    states = data_df["observation.state"].tolist()
    actions = data_df["action"].tolist()
    episode_indices = data_df["episode_index"].values
    task_indices = data_df["task_index"].values
    global_indices = data_df["index"].values

    # Determine dimensions from data if not specified
    num_state = len(np.array(states[0], dtype=np.float32)[joint_slice])
    num_action = len(np.array(actions[0], dtype=np.float32))

    # Detect image dimensions from first successful grounded image
    global IMG_H, IMG_W
    for idx in global_indices:
        for cam in cameras:
            img = get_grounded_image(idx, cam, grounded_dir)
            if img is not None:
                IMG_H, IMG_W = img.shape[0], img.shape[1]
                break
        if IMG_H is not None:
            break
    if IMG_H is None:
        raise RuntimeError("No successfully grounded images found — cannot determine image dimensions")

    print(f"\n  Cameras: {cameras}")
    print(f"  Image size: {IMG_H}x{IMG_W}")
    print(f"  State dim: {num_state}, Action dim: {num_action}")

    # Define features
    features = {}
    for cam in cameras:
        features[f"observation.images.{cam}"] = {
            "dtype": "image",
            "shape": (IMG_H, IMG_W, 3),
            "names": ["height", "width", "channels"],
        }
    features["observation.state"] = {
        "dtype": "float32",
        "shape": (num_state,),
        "names": [f"joint_{i}" for i in range(num_state)],
    }
    features["action"] = {
        "dtype": "float32",
        "shape": (num_action,),
        "names": [f"action_{i}" for i in range(num_action)],
    }

    print(f"\nCreating LeRobot dataset at: {output_dir}")
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=features,
        root=output_dir,
        robot_type="openarm",
        use_videos=False,
        image_writer_threads=4,
    )

    # Tracking stats
    stats = {
        "grounded_used": 0,
        "stale_filled": 0,
        "black_filled": 0,
    }
    black_image = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)

    # Process frame by frame, grouped by episode
    current_episode = -1
    last_good: dict[str, np.ndarray | None] = {cam: None for cam in cameras}

    total_frames = len(data_df)
    num_episodes = data_df["episode_index"].nunique()

    pbar = tqdm(range(total_frames), desc="Converting frames")
    for i in pbar:
        ep_idx = int(episode_indices[i])
        task_idx = int(task_indices[i])
        global_idx = int(global_indices[i])

        # Episode boundary: save previous episode and reset trackers
        if ep_idx != current_episode:
            if current_episode >= 0:
                dataset.save_episode()
            current_episode = ep_idx
            last_good = {cam: None for cam in cameras}
            pbar.set_postfix(episode=ep_idx)

        # Build frame dict
        frame = {
            "task": tasks[task_idx],
            "observation.state": np.array(states[i], dtype=np.float32)[joint_slice],
            "action": np.array(actions[i], dtype=np.float32),
        }

        # Load grounded images for each camera
        for cam in cameras:
            img = get_grounded_image(global_idx, cam, grounded_dir)

            if img is not None:
                last_good[cam] = img
                stats["grounded_used"] += 1
            elif last_good[cam] is not None:
                img = last_good[cam]
                stats["stale_filled"] += 1
            else:
                img = black_image
                stats["black_filled"] += 1

            frame[f"observation.images.{cam}"] = img

        dataset.add_frame(frame)

    # Save the last episode
    if current_episode >= 0:
        dataset.save_episode()

    print("\nFinalizing dataset...")
    dataset.finalize()

    # Print summary
    total_camera_frames = total_frames * len(cameras)
    print(f"\nConversion complete!")
    print(f"  Output: {output_dir}")
    print(f"  Total frames: {total_frames}")
    print(f"  Episodes: {num_episodes}")
    print(f"  Camera-frames breakdown ({total_camera_frames} total):")
    print(f"    Grounded (fresh): {stats['grounded_used']:>7d}  ({100*stats['grounded_used']/total_camera_frames:.1f}%)")
    print(f"    Stale-filled:     {stats['stale_filled']:>7d}  ({100*stats['stale_filled']/total_camera_frames:.1f}%)")
    print(f"    Black placeholder:{stats['black_filled']:>7d}  ({100*stats['black_filled']/total_camera_frames:.1f}%)")


if __name__ == "__main__":
    main()
