#!/usr/bin/env python3
"""Download a BridgeData V2 subset (LeRobot format) for FactoryLens evaluation.

Instead of downloading the full BridgeData V2 dataset (53K episodes, 100+ GB),
this script pulls only the 4 target tasks (~240 episodes, ~100 MB) and creates
a clean, self-contained LeRobot v2.0 dataset with contiguous episode indices.

Source: https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot

Usage:
    python scripts/download_bridge_subset.py --output_dir ./datasets/bridge_v2_subset

The resulting dataset can be directly used with the FactoryLens perception pipeline:
    bash scripts/preprocess_grounding.sh --dataset_dir ./datasets/bridge_v2_subset ...
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

REPO_ID = "IPEC-COMMUNITY/bridge_orig_lerobot"
REPO_TYPE = "dataset"
CHUNK_SIZE = 1000

# Target tasks for FactoryLens evaluation — tabletop pick-and-place across
# varied surface textures (dark wood, light wood, white)
TARGET_TASKS = [
    "put banana in colander",
    "put spatula on cutting board",
    "put cucumber in cup",
    "put sushi on plate",
]

VIDEO_KEYS = [
    "observation.images.image_0",
    "observation.images.image_1",
    "observation.images.image_2",
    "observation.images.image_3",
]


def download_metadata(cache_dir: str | None) -> tuple[list[dict], dict, dict]:
    """Download and parse metadata files from HuggingFace."""
    logger.info("Downloading metadata from %s ...", REPO_ID)

    meta = {}
    for fname in ["episodes.jsonl", "tasks.jsonl", "info.json", "stats.json"]:
        meta[fname] = hf_hub_download(
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            filename=f"meta/{fname}",
            cache_dir=cache_dir,
        )

    episodes = []
    with open(meta["episodes.jsonl"]) as f:
        for line in f:
            episodes.append(json.loads(line))

    with open(meta["info.json"]) as f:
        info = json.load(f)

    with open(meta["stats.json"]) as f:
        stats = json.load(f)

    return episodes, info, stats


def find_target_episodes(episodes: list[dict]) -> list[dict]:
    """Filter and sort episodes matching target tasks."""
    matching = []
    for ep in episodes:
        ep_tasks = ep.get("tasks", [])
        if any(task in ep_tasks for task in TARGET_TASKS):
            matching.append(ep)

    matching.sort(key=lambda e: e["episode_index"])
    return matching


def download_episode_files(
    episode_index: int,
    new_index: int,
    output_dir: Path,
    cache_dir: str | None,
) -> None:
    """Download parquet + 4 video files for one episode, saving with new index."""
    old_chunk = episode_index // CHUNK_SIZE
    new_chunk = new_index // CHUNK_SIZE

    # Parquet
    parquet_hf = f"data/chunk-{old_chunk:03d}/episode_{episode_index:06d}.parquet"
    local = hf_hub_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        filename=parquet_hf,
        cache_dir=cache_dir,
    )
    dest_dir = output_dir / f"data/chunk-{new_chunk:03d}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(local, dest_dir / f"episode_{new_index:06d}.parquet")

    # Videos (4 cameras)
    for vkey in VIDEO_KEYS:
        video_hf = (
            f"videos/chunk-{old_chunk:03d}/{vkey}/episode_{episode_index:06d}.mp4"
        )
        local = hf_hub_download(
            repo_id=REPO_ID,
            repo_type=REPO_TYPE,
            filename=video_hf,
            cache_dir=cache_dir,
        )
        vdir = output_dir / f"videos/chunk-{new_chunk:03d}/{vkey}"
        vdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, vdir / f"episode_{new_index:06d}.mp4")


def reindex_parquet(
    parquet_path: Path,
    new_episode_index: int,
    new_task_index: int,
    global_offset: int,
) -> int:
    """Rewrite parquet with updated episode/task/global indices. Returns frame count."""
    df = pd.read_parquet(parquet_path)
    n_frames = len(df)

    df["episode_index"] = new_episode_index
    df["task_index"] = new_task_index
    df["frame_index"] = range(n_frames)
    df["index"] = range(global_offset, global_offset + n_frames)

    df.to_parquet(parquet_path, index=False)
    return n_frames


def main():
    parser = argparse.ArgumentParser(
        description="Download a BridgeData V2 subset for FactoryLens evaluation.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./datasets/bridge_v2_subset",
        help="Where to save the subset (default: ./datasets/bridge_v2_subset)",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="HuggingFace cache directory (default: HF default)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        logger.error("Output directory already exists: %s", output_dir)
        logger.error("Remove it first or choose a different path.")
        raise SystemExit(1)

    output_dir.mkdir(parents=True)

    # --- 1. Download & parse metadata ---
    episodes_all, orig_info, orig_stats = download_metadata(args.cache_dir)

    # --- 2. Find target episodes ---
    target_episodes = find_target_episodes(episodes_all)
    logger.info(
        "Found %d episodes across %d target tasks:",
        len(target_episodes),
        len(TARGET_TASKS),
    )
    for task in TARGET_TASKS:
        count = sum(
            1 for e in target_episodes if task in e.get("tasks", [])
        )
        logger.info("  %-35s %d episodes", task, count)

    # Map task name -> new contiguous index
    task_to_idx = {task: i for i, task in enumerate(TARGET_TASKS)}

    # --- 3. Download episode files ---
    n_total = len(target_episodes)
    logger.info("Downloading %d episodes (5 files each) ...", n_total)

    for new_idx, ep in enumerate(target_episodes):
        old_idx = ep["episode_index"]
        if new_idx % 20 == 0 or new_idx == n_total - 1:
            logger.info(
                "  [%d/%d] episode %d -> %d",
                new_idx + 1,
                n_total,
                old_idx,
                new_idx,
            )
        download_episode_files(old_idx, new_idx, output_dir, args.cache_dir)

    # --- 4. Re-index parquet files ---
    logger.info("Re-indexing parquet files ...")
    global_offset = 0
    new_episodes = []

    for new_idx, ep in enumerate(target_episodes):
        new_chunk = new_idx // CHUNK_SIZE
        parquet_path = (
            output_dir / f"data/chunk-{new_chunk:03d}/episode_{new_idx:06d}.parquet"
        )

        # Determine which target task this episode belongs to
        ep_task = next(t for t in TARGET_TASKS if t in ep.get("tasks", []))
        new_task_idx = task_to_idx[ep_task]

        n_frames = reindex_parquet(
            parquet_path, new_idx, new_task_idx, global_offset
        )

        new_episodes.append({
            "episode_index": new_idx,
            "tasks": [ep_task],
            "length": n_frames,
        })
        global_offset += n_frames

    # --- 5. Write metadata ---
    logger.info("Writing metadata ...")
    meta_dir = output_dir / "meta"
    meta_dir.mkdir(parents=True)

    # info.json
    new_info = {
        "codebase_version": "v2.0",
        "robot_type": orig_info["robot_type"],
        "total_episodes": len(target_episodes),
        "total_frames": global_offset,
        "total_tasks": len(TARGET_TASKS),
        "total_videos": len(target_episodes) * len(VIDEO_KEYS),
        "total_chunks": (len(target_episodes) - 1) // CHUNK_SIZE + 1,
        "chunks_size": CHUNK_SIZE,
        "fps": orig_info["fps"],
        "splits": {"train": f"0:{len(target_episodes)}"},
        "data_path": orig_info["data_path"],
        "video_path": orig_info["video_path"],
        "features": orig_info["features"],
    }
    with open(meta_dir / "info.json", "w") as f:
        json.dump(new_info, f, indent=4)

    # episodes.jsonl
    with open(meta_dir / "episodes.jsonl", "w") as f:
        for ep in new_episodes:
            f.write(json.dumps(ep) + "\n")

    # tasks.jsonl
    with open(meta_dir / "tasks.jsonl", "w") as f:
        for idx, task in enumerate(TARGET_TASKS):
            f.write(json.dumps({"task_index": idx, "task": task}) + "\n")

    # stats.json — copied from full dataset, which is fine for running the
    # perception pipeline.  If you plan to *train* a policy on this subset or
    # deploy on a real robot, recompute stats with:
    #   python scripts/recompute_stats.py <output_dir>
    with open(meta_dir / "stats.json", "w") as f:
        json.dump(orig_stats, f, indent=4)

    # --- Summary ---
    total_bytes = sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file())
    logger.info("Done! Dataset saved to: %s", output_dir)
    logger.info("  Episodes: %d", len(target_episodes))
    logger.info("  Frames:   %d", global_offset)
    logger.info("  Tasks:    %d", len(TARGET_TASKS))
    logger.info("  Size:     %.1f MB", total_bytes / (1024 * 1024))
    logger.info("")
    logger.warning(
        "stats.json is copied from the full dataset. If you plan to train "
        "a policy or deploy on a robot, recompute stats with: "
        "python scripts/recompute_stats.py %s",
        output_dir,
    )
    logger.info("")
    logger.info("Next step — run the FactoryLens perception pipeline:")
    logger.info(
        "  bash scripts/preprocess_grounding.sh "
        "--dataset_dir %s --preprocessed_dir ./outputs/bridge_v2_grounded",
        output_dir,
    )


if __name__ == "__main__":
    main()
