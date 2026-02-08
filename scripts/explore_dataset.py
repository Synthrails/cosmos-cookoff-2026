"""
Step 1: Dataset Exploration Script

Thoroughly explores the LeRobot-format OpenArm dataset:
- Directory structure and file inventory
- Parquet schema (columns, dtypes, shapes)
- Task descriptions
- Episode metadata
- Action and state dimensions, ranges, statistics
- Extracts and saves example frames from MP4 videos
- Generates a visual summary grid

Usage:
    python scripts/explore_dataset.py --dataset_dir /path/to/dataset
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def explore_directory_structure(dataset_dir: str) -> dict:
    """Walk the dataset directory and categorize files."""
    structure = {"parquet": [], "mp4": [], "json": [], "other": []}
    for root, dirs, files in os.walk(dataset_dir):
        for f in files:
            full = os.path.join(root, f)
            rel = os.path.relpath(full, dataset_dir)
            if f.endswith(".parquet"):
                structure["parquet"].append(rel)
            elif f.endswith(".mp4"):
                structure["mp4"].append(rel)
            elif f.endswith(".json"):
                structure["json"].append(rel)
            else:
                structure["other"].append(rel)
    return structure


def load_info_json(dataset_dir: str) -> dict:
    """Load and return meta/info.json."""
    path = os.path.join(dataset_dir, "meta", "info.json")
    if not os.path.exists(path):
        print(f"  [WARN] info.json not found at {path}")
        return {}
    with open(path) as f:
        return json.load(f)


def load_stats_json(dataset_dir: str) -> dict:
    """Load and return meta/stats.json."""
    path = os.path.join(dataset_dir, "meta", "stats.json")
    if not os.path.exists(path):
        print(f"  [WARN] stats.json not found at {path}")
        return {}
    with open(path) as f:
        return json.load(f)


def inspect_parquet(path: str, max_rows: int = 5) -> pd.DataFrame:
    """Read parquet file and return a DataFrame preview."""
    table = pq.read_table(path)
    schema = table.schema
    print(f"\n  Parquet: {os.path.basename(path)}")
    print(f"  Rows: {table.num_rows}, Columns: {table.num_columns}")
    print(f"  Schema:")
    for field in schema:
        print(f"    {field.name}: {field.type}")
    df = table.to_pandas()
    return df.head(max_rows)


def load_tasks(dataset_dir: str) -> pd.DataFrame:
    """Load task descriptions from meta/tasks.parquet."""
    path = os.path.join(dataset_dir, "meta", "tasks.parquet")
    if not os.path.exists(path):
        print(f"  [WARN] tasks.parquet not found")
        return pd.DataFrame()
    return pq.read_table(path).to_pandas()


def load_episodes(dataset_dir: str) -> pd.DataFrame:
    """Load episode metadata."""
    path = os.path.join(dataset_dir, "meta", "episodes", "chunk-000", "file-000.parquet")
    if not os.path.exists(path):
        print(f"  [WARN] episodes parquet not found")
        return pd.DataFrame()
    return pq.read_table(path).to_pandas()


def load_data(dataset_dir: str) -> pd.DataFrame:
    """Load main data parquet (first chunk)."""
    path = os.path.join(dataset_dir, "data", "chunk-000", "file-000.parquet")
    if not os.path.exists(path):
        print(f"  [WARN] data parquet not found")
        return pd.DataFrame()
    return pq.read_table(path).to_pandas()


def extract_frames_from_video(
    video_path: str, frame_indices: list[int]
) -> list[np.ndarray]:
    """Extract specific frames from an MP4 video file.

    Returns list of RGB numpy arrays (H, W, 3) uint8.
    """
    frames = []
    if not os.path.exists(video_path):
        print(f"  [WARN] Video not found: {video_path}")
        return frames

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for idx in frame_indices:
        if idx >= total_frames:
            print(f"  [WARN] Frame {idx} exceeds video length {total_frames}")
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame_bgr = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        else:
            print(f"  [WARN] Failed to read frame {idx}")
    cap.release()
    return frames


def find_video_files(dataset_dir: str) -> dict[str, str]:
    """Find all camera video files, return {camera_name: path}."""
    videos = {}
    video_dir = os.path.join(dataset_dir, "videos")
    if not os.path.exists(video_dir):
        return videos
    for cam_dir in sorted(os.listdir(video_dir)):
        cam_path = os.path.join(video_dir, cam_dir)
        if os.path.isdir(cam_path):
            # Find first mp4 in chunk-000
            chunk_path = os.path.join(cam_path, "chunk-000")
            if os.path.exists(chunk_path):
                for f in sorted(os.listdir(chunk_path)):
                    if f.endswith(".mp4"):
                        videos[cam_dir] = os.path.join(chunk_path, f)
                        break
    return videos


def plot_action_state_timeseries(
    data_df: pd.DataFrame, output_path: str, max_frames: int = 300
) -> None:
    """Plot action and state trajectories for the first episode."""
    subset = data_df.head(max_frames)

    # Extract arrays
    states = np.array(subset["observation.state"].tolist())
    actions = np.array(subset["action"].tolist())
    timestamps = subset["timestamp"].values

    n_joints = states.shape[1]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # State plot
    ax = axes[0]
    for j in range(n_joints):
        ax.plot(timestamps, states[:, j], linewidth=0.8, alpha=0.7, label=f"j{j}")
    ax.set_ylabel("Joint Position (rad)")
    ax.set_title(f"Proprioceptive State ({n_joints} joints)")
    ax.legend(fontsize=6, ncol=8, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Action plot
    ax = axes[1]
    for j in range(n_joints):
        ax.plot(timestamps, actions[:, j], linewidth=0.8, alpha=0.7, label=f"j{j}")
    ax.set_ylabel("Joint Command (rad)")
    ax.set_xlabel("Time (s)")
    ax.set_title(f"Action Trajectory ({n_joints} joints)")
    ax.legend(fontsize=6, ncol=8, loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved action/state plot: {output_path}")


def save_frame_grid(
    frames_by_camera: dict[str, list[np.ndarray]],
    frame_indices: list[int],
    output_path: str,
) -> None:
    """Save a grid of extracted frames: rows=cameras, cols=frame indices."""
    cameras = sorted(frames_by_camera.keys())
    n_cams = len(cameras)
    n_frames = len(frame_indices)

    if n_cams == 0 or n_frames == 0:
        print("  [WARN] No frames to plot")
        return

    fig, axes = plt.subplots(
        n_cams, n_frames, figsize=(4 * n_frames, 3.5 * n_cams), squeeze=False
    )

    for row, cam in enumerate(cameras):
        cam_frames = frames_by_camera[cam]
        for col in range(n_frames):
            ax = axes[row][col]
            if col < len(cam_frames):
                ax.imshow(cam_frames[col])
                if row == 0:
                    ax.set_title(f"Frame {frame_indices[col]}", fontsize=10)
            else:
                ax.set_visible(False)
            ax.axis("off")
            if col == 0:
                # Shorten camera name for label
                short_name = cam.replace("observation.images.", "")
                ax.set_ylabel(short_name, fontsize=10, rotation=0, labelpad=60, va="center")

    plt.suptitle("Example Frames from Dataset", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved frame grid: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Explore LeRobot dataset")
    parser.add_argument(
        "--dataset_dir",
        type=str,
        required=True,
        help="Path to a LeRobot-format dataset directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/synthrails/grounded_vla_training/outputs/exploration",
        help="Where to save exploration outputs",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    dataset_name = os.path.basename(dataset_dir.rstrip("/"))
    print(f"\n{'='*70}")
    print(f"  DATASET EXPLORATION: {dataset_name}")
    print(f"  Path: {dataset_dir}")
    print(f"{'='*70}")

    # ---- 1. Directory structure ----
    print(f"\n--- 1. Directory Structure ---")
    structure = explore_directory_structure(dataset_dir)
    for category, files in structure.items():
        print(f"  {category}: {len(files)} files")
        for f in files[:5]:
            print(f"    {f}")
        if len(files) > 5:
            print(f"    ... and {len(files) - 5} more")

    # ---- 2. info.json ----
    print(f"\n--- 2. Dataset Info (meta/info.json) ---")
    info = load_info_json(dataset_dir)
    if info:
        for key in [
            "codebase_version", "robot_type", "total_episodes",
            "total_frames", "total_tasks", "fps", "chunks_size", "splits",
        ]:
            if key in info:
                print(f"  {key}: {info[key]}")

        if "features" in info:
            print(f"\n  Features:")
            for feat_name, feat_info in info["features"].items():
                shape = feat_info.get("shape", "?")
                dtype = feat_info.get("dtype", "?")
                print(f"    {feat_name}: shape={shape}, dtype={dtype}")

    # ---- 3. Tasks ----
    print(f"\n--- 3. Task Descriptions ---")
    tasks_df = load_tasks(dataset_dir)
    if not tasks_df.empty:
        print(tasks_df.to_string(index=False))
    else:
        print("  No tasks found")

    # ---- 4. Episodes ----
    print(f"\n--- 4. Episode Metadata ---")
    episodes_df = load_episodes(dataset_dir)
    if not episodes_df.empty:
        # Show key columns only
        key_cols = [c for c in episodes_df.columns if not c.startswith("stats")]
        print(f"  Columns: {key_cols}")
        print(f"  Number of episodes: {len(episodes_df)}")
        for _, row in episodes_df.iterrows():
            ep_idx = row.get("episode_index", "?")
            length = row.get("length", "?")
            tasks = row.get("tasks", "?")
            print(f"    Episode {ep_idx}: {length} frames, tasks={tasks}")

    # ---- 5. Data schema and samples ----
    print(f"\n--- 5. Data Schema & Samples ---")
    data_df = load_data(dataset_dir)
    if not data_df.empty:
        # Print schema via parquet
        data_path = os.path.join(dataset_dir, "data", "chunk-000", "file-000.parquet")
        preview = inspect_parquet(data_path, max_rows=3)

        # Action & state dimensions
        first_state = data_df["observation.state"].iloc[0]
        first_action = data_df["action"].iloc[0]
        state_dim = len(first_state) if hasattr(first_state, "__len__") else 1
        action_dim = len(first_action) if hasattr(first_action, "__len__") else 1

        print(f"\n  State dimension: {state_dim}")
        print(f"  Action dimension: {action_dim}")

        # Compute ranges across entire dataset
        all_states = np.array(data_df["observation.state"].tolist())
        all_actions = np.array(data_df["action"].tolist())

        print(f"\n  State range per joint:")
        for j in range(state_dim):
            mn, mx, mean = all_states[:, j].min(), all_states[:, j].max(), all_states[:, j].mean()
            print(f"    Joint {j:2d}: min={mn:+.4f}, max={mx:+.4f}, mean={mean:+.4f}")

        print(f"\n  Action range per joint:")
        for j in range(action_dim):
            mn, mx, mean = all_actions[:, j].min(), all_actions[:, j].max(), all_actions[:, j].mean()
            print(f"    Joint {j:2d}: min={mn:+.4f}, max={mx:+.4f}, mean={mean:+.4f}")

        # Example rows
        print(f"\n  First 3 rows (state + action + indices):")
        show_cols = ["frame_index", "episode_index", "timestamp", "task_index"]
        for i in range(min(3, len(data_df))):
            row = data_df.iloc[i]
            print(f"    Row {i}:")
            for c in show_cols:
                if c in data_df.columns:
                    print(f"      {c}: {row[c]}")
            print(f"      state[:4]: {list(np.round(row['observation.state'][:4], 4))}")
            print(f"      action[:4]: {list(np.round(row['action'][:4], 4))}")

        # Plot timeseries
        ts_path = os.path.join(output_dir, f"{dataset_name}_action_state.png")
        plot_action_state_timeseries(data_df, ts_path)
    else:
        print("  No data found")

    # ---- 6. Video frames ----
    print(f"\n--- 6. Video Frames ---")
    videos = find_video_files(dataset_dir)
    if not videos:
        print("  No video files found")
    else:
        for cam, vpath in videos.items():
            cap = cv2.VideoCapture(vpath)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            short = cam.replace("observation.images.", "")
            print(f"  {short}: {total} frames, {w}x{h}, {fps:.1f} fps")
            print(f"    Path: {vpath}")

        # Extract sample frames: first, middle, last
        total_frames = int(cv2.VideoCapture(list(videos.values())[0]).get(cv2.CAP_PROP_FRAME_COUNT))
        sample_indices = [0, total_frames // 4, total_frames // 2, 3 * total_frames // 4, total_frames - 1]
        sample_indices = sorted(set(idx for idx in sample_indices if idx >= 0))

        print(f"\n  Extracting frames at indices: {sample_indices}")
        frames_by_camera = {}
        for cam, vpath in videos.items():
            short = cam.replace("observation.images.", "")
            extracted = extract_frames_from_video(vpath, sample_indices)
            frames_by_camera[cam] = extracted
            print(f"    {short}: extracted {len(extracted)} frames, shape={extracted[0].shape if extracted else 'N/A'}")

        # Save grid
        grid_path = os.path.join(output_dir, f"{dataset_name}_frame_grid.png")
        save_frame_grid(frames_by_camera, sample_indices, grid_path)

        # Save individual frames for later pipeline testing
        frames_dir = os.path.join(output_dir, "sample_frames")
        os.makedirs(frames_dir, exist_ok=True)
        for cam, cam_frames in frames_by_camera.items():
            short = cam.replace("observation.images.", "")
            for i, frame in enumerate(cam_frames):
                fname = f"{dataset_name}_{short}_frame{sample_indices[i]:04d}.png"
                fpath = os.path.join(frames_dir, fname)
                # Save as RGB PNG
                cv2.imwrite(fpath, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        print(f"  Saved individual frames to: {frames_dir}")

    # ---- 7. Stats summary ----
    print(f"\n--- 7. Normalization Stats (meta/stats.json) ---")
    stats = load_stats_json(dataset_dir)
    if stats:
        for feat_name, feat_stats in stats.items():
            if "mean" in feat_stats:
                mean_vals = feat_stats["mean"]
                # Check if values are flat scalars (not nested lists)
                if isinstance(mean_vals, list) and len(mean_vals) <= 20:
                    # Check if first element is a number (not a nested list)
                    if mean_vals and isinstance(mean_vals[0], (int, float)):
                        print(f"  {feat_name}:")
                        print(f"    mean: {[round(v, 4) for v in mean_vals[:8]]}{'...' if len(mean_vals) > 8 else ''}")
                        if "min" in feat_stats:
                            print(f"    min:  {[round(v, 4) for v in feat_stats['min'][:8]]}{'...' if len(feat_stats['min']) > 8 else ''}")
                        if "max" in feat_stats:
                            print(f"    max:  {[round(v, 4) for v in feat_stats['max'][:8]]}{'...' if len(feat_stats['max']) > 8 else ''}")
                    else:
                        print(f"  {feat_name}: nested data (image stats, skipping details)")
                elif isinstance(mean_vals, list):
                    print(f"  {feat_name}: {len(mean_vals)}-dim (image data, skipping)")
                elif isinstance(mean_vals, (int, float)):
                    print(f"  {feat_name}: mean={mean_vals}")
                else:
                    print(f"  {feat_name}: complex stats (skipping)")

    print(f"\n{'='*70}")
    print(f"  EXPLORATION COMPLETE")
    print(f"  Outputs saved to: {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
