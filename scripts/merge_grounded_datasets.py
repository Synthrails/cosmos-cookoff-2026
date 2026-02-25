#!/usr/bin/env python3
"""Merge multiple grounded LeRobot datasets into a single combined dataset.

Reads multiple grounded LeRobot datasets (each with parquet + images) and
produces one unified dataset with re-indexed episodes, frames, and tasks.

Usage:
    python -m scripts.merge_grounded_datasets \
        --datasets /path/to/dataset1 /path/to/dataset2 \
        --output_dir /path/to/output \
        --repo_id combined-grounded
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

sys.path.insert(0, "/home/synthrails/lerobot/src")
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def load_dataset_info(dataset_dir: Path) -> dict:
    """Load info.json from a LeRobot dataset."""
    with open(dataset_dir / "meta" / "info.json") as f:
        return json.load(f)


def load_all_parquets(dataset_dir: Path) -> pd.DataFrame:
    """Load and concatenate all data parquet files from a dataset."""
    data_dir = dataset_dir / "data"
    all_dfs = []
    for pf in sorted(data_dir.rglob("*.parquet")):
        df = pd.read_parquet(pf)
        all_dfs.append(df)
    if not all_dfs:
        raise FileNotFoundError(f"No parquet files in {data_dir}")
    combined = pd.concat(all_dfs, ignore_index=True)
    return combined.sort_values("index").reset_index(drop=True)


def load_tasks(dataset_dir: Path) -> dict[int, str]:
    """Load task_index -> description mapping."""
    tasks_path = dataset_dir / "meta" / "tasks.parquet"
    if tasks_path.exists():
        df = pd.read_parquet(tasks_path)
        return {int(row["task_index"]): desc for desc, row in df.iterrows()}
    return {0: "Perform the robotic manipulation task"}


def main():
    parser = argparse.ArgumentParser(
        description="Merge multiple grounded LeRobot datasets",
    )
    parser.add_argument(
        "--datasets", type=str, nargs="+", required=True,
        help="Paths to grounded LeRobot datasets to merge",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Root directory for the output merged dataset",
    )
    parser.add_argument(
        "--repo_id", type=str, required=True,
        help="LeRobot repo ID for the merged dataset",
    )
    args = parser.parse_args()

    dataset_dirs = [Path(d) for d in args.datasets]
    output_dir = Path(args.output_dir)

    # Validate all datasets exist and have matching features
    print("Validating datasets...")
    infos = []
    for d in dataset_dirs:
        info = load_dataset_info(d)
        infos.append(info)
        print(f"  {d.name}: {info['total_episodes']} episodes, "
              f"{info['total_frames']} frames")

    # Check feature compatibility
    ref_features = infos[0]["features"]
    ref_action_shape = ref_features["action"]["shape"]
    ref_state_shape = ref_features["observation.state"]["shape"]
    for i, info in enumerate(infos[1:], 1):
        feat = info["features"]
        assert feat["action"]["shape"] == ref_action_shape, (
            f"Dataset {i} action shape {feat['action']['shape']} != "
            f"reference {ref_action_shape}"
        )
        assert feat["observation.state"]["shape"] == ref_state_shape, (
            f"Dataset {i} state shape {feat['observation.state']['shape']} != "
            f"reference {ref_state_shape}"
        )

    # Identify camera keys (intersection of all datasets)
    camera_keys = None
    for info in infos:
        cams = {k for k in info["features"]
                if k.startswith("observation.images.")}
        if camera_keys is None:
            camera_keys = cams
        else:
            camera_keys &= cams

    if not camera_keys:
        raise ValueError("No common camera keys across datasets")
    camera_keys = sorted(camera_keys)
    cameras = [k.replace("observation.images.", "") for k in camera_keys]
    print(f"\n  Common cameras: {cameras}")

    # Build features dict for the merged dataset
    num_joints = ref_action_shape[0]
    features = {}
    for cam in cameras:
        features[f"observation.images.{cam}"] = {
            "dtype": "image",
            "shape": [480, 640, 3],
            "names": ["height", "width", "channels"],
        }
    features["observation.state"] = {
        "dtype": "float32",
        "shape": [num_joints],
        "names": [f"joint_{i}" for i in range(num_joints)],
    }
    features["action"] = {
        "dtype": "float32",
        "shape": [num_joints],
        "names": [f"action_joint_{i}" for i in range(num_joints)],
    }

    # Create output dataset
    dataset_root = output_dir / args.repo_id
    print(f"\nCreating merged dataset at: {dataset_root}")
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=infos[0]["fps"],
        features=features,
        root=dataset_root,
        robot_type=infos[0].get("robot_type", "openarm"),
        use_videos=False,
        image_writer_threads=4,
    )

    # Process each source dataset
    total_frames_added = 0
    total_episodes_added = 0

    for ds_idx, ds_dir in enumerate(dataset_dirs):
        info = infos[ds_idx]
        tasks = load_tasks(ds_dir)
        df = load_all_parquets(ds_dir)
        n_frames = len(df)
        n_episodes = df["episode_index"].nunique()

        print(f"\nProcessing dataset {ds_idx + 1}/{len(dataset_dirs)}: "
              f"{ds_dir.name} ({n_frames} frames, {n_episodes} episodes)")

        current_episode = -1
        pbar = tqdm(range(n_frames), desc=f"  [{ds_dir.name}]")

        for i in pbar:
            row = df.iloc[i]
            ep_idx = int(row["episode_index"])

            # Episode boundary
            if ep_idx != current_episode:
                if current_episode >= 0:
                    dataset.save_episode()
                    total_episodes_added += 1
                current_episode = ep_idx
                pbar.set_postfix(episode=ep_idx)

            # Build frame
            task_idx = int(row.get("task_index", 0))
            task_desc = tasks.get(task_idx, "Perform the robotic manipulation task")

            frame = {
                "task": task_desc,
                "observation.state": np.array(
                    row["observation.state"], dtype=np.float32
                ),
                "action": np.array(row["action"], dtype=np.float32),
            }

            # Load images from parquet (stored as dicts with 'bytes' key)
            for cam in cameras:
                img_key = f"observation.images.{cam}"
                img_data = row[img_key]

                if isinstance(img_data, dict) and "bytes" in img_data:
                    # Decode PNG bytes
                    from PIL import Image
                    import io
                    img = np.array(
                        Image.open(io.BytesIO(img_data["bytes"])).convert("RGB")
                    )
                elif isinstance(img_data, np.ndarray):
                    img = img_data
                elif isinstance(img_data, dict) and "path" in img_data:
                    # File path reference
                    from PIL import Image
                    img_path = ds_dir / img_data["path"]
                    img = np.array(Image.open(img_path).convert("RGB"))
                else:
                    # Fallback: black image
                    img = np.zeros((480, 640, 3), dtype=np.uint8)

                frame[img_key] = img

            dataset.add_frame(frame)
            total_frames_added += 1

        # Save the last episode of this dataset
        if current_episode >= 0:
            dataset.save_episode()
            total_episodes_added += 1

    print("\nFinalizing merged dataset...")
    dataset.finalize()

    print(f"\nMerge complete!")
    print(f"  Output: {dataset_root}")
    print(f"  Total frames: {total_frames_added}")
    print(f"  Total episodes: {total_episodes_added}")
    print(f"  Cameras: {cameras}")
    print(f"  Action/State dim: {num_joints}")


if __name__ == "__main__":
    main()
