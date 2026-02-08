"""
Offline dataset preprocessor: loads a LeRobot dataset, applies the grounding
pipeline to every frame, and saves grounded observations alongside original data.

Features:
- Resumable: skips already-processed frames (checks output dir)
- Fault-tolerant: logs errors, substitutes fallbacks, continues
- Progress bar with episode, frame count, skip count, ETA

Usage:
    python -m scripts.preprocess_dataset \
        --dataset_dir /path/to/lerobot/dataset \
        --output_dir /path/to/output \
        --config config/pipeline.yaml \
        --camera observation.images.cam_0
"""

import argparse
import gc
import json
import logging
import os
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import yaml
from PIL import Image
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_pipeline_config(config_path: str) -> dict:
    """Load pipeline configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_dataset_metadata(dataset_dir: str) -> dict:
    """Load dataset info.json and return metadata."""
    info_path = os.path.join(dataset_dir, "meta", "info.json")
    with open(info_path) as f:
        return json.load(f)


def get_episode_boundaries(dataset_dir: str) -> list[dict]:
    """Load episode boundaries from metadata.

    Returns:
        List of dicts with keys: episode_index, length (frame count).
    """
    ep_dir = os.path.join(dataset_dir, "meta", "episodes")
    episodes = []
    for chunk_dir in sorted(Path(ep_dir).rglob("*.parquet")):
        df = pq.read_table(str(chunk_dir)).to_pandas()
        for _, row in df.iterrows():
            episodes.append({
                "episode_index": int(row["episode_index"]),
                "length": int(row.get("length", row.get("total_frames", 0))),
            })
    return sorted(episodes, key=lambda e: e["episode_index"])


def get_task_descriptions(dataset_dir: str) -> dict[int, str]:
    """Load task descriptions from tasks.parquet.

    Returns:
        Dict mapping task_index -> task description string.
    """
    tasks_path = os.path.join(dataset_dir, "meta", "tasks.parquet")
    if not os.path.exists(tasks_path):
        return {0: "Perform the robotic manipulation task"}

    df = pq.read_table(tasks_path).to_pandas()
    tasks = {}

    # The task description can be in different columns/index
    for col in df.columns:
        if col != "task_index" and df[col].dtype == object:
            for idx, row in df.iterrows():
                task_idx = int(row.get("task_index", idx)) if "task_index" in df.columns else int(idx)
                tasks[task_idx] = str(row[col])
            break

    # Check if description is in the index
    if not tasks and df.index.dtype == object:
        for i, val in enumerate(df.index):
            tasks[i] = str(val)

    if not tasks:
        tasks = {0: "Perform the robotic manipulation task"}

    return tasks


def get_episode_task_index(dataset_dir: str) -> dict[int, int]:
    """Map episode_index -> task_index from the data parquet files."""
    data_dir = os.path.join(dataset_dir, "data")
    episode_tasks = {}
    for parquet_file in sorted(Path(data_dir).rglob("*.parquet")):
        df = pq.read_table(str(parquet_file)).to_pandas()
        if "episode_index" in df.columns and "task_index" in df.columns:
            for ep_idx in df["episode_index"].unique():
                ep_data = df[df["episode_index"] == ep_idx]
                task_idx = int(ep_data["task_index"].iloc[0])
                episode_tasks[int(ep_idx)] = task_idx
    return episode_tasks


def get_video_info(video_path: str) -> tuple[int, int, int, float]:
    """Get video metadata using PyAV: (total_frames, width, height, fps)."""
    container = av.open(video_path)
    stream = container.streams.video[0]
    total_frames = stream.frames
    width = stream.width
    height = stream.height
    fps = float(stream.average_rate)
    container.close()
    return total_frames, width, height, fps


def extract_frame(
    video_path: str,
    frame_idx: int,
    width: int,
    height: int,
    fps: float = 30.0,
) -> Image.Image | None:
    """Extract a single frame using PyAV.

    Args:
        video_path: Path to MP4 file.
        frame_idx: 0-based frame index.
        width: Expected frame width (unused, kept for API compat).
        height: Expected frame height (unused, kept for API compat).
        fps: Video frame rate (unused, kept for API compat).

    Returns:
        RGB PIL Image, or None on failure.
    """
    try:
        container = av.open(video_path)
        for i, frame in enumerate(container.decode(video=0)):
            if i == frame_idx:
                arr = frame.to_ndarray(format="rgb24")
                container.close()
                return Image.fromarray(arr)
        container.close()
        return None
    except Exception as e:
        logger.warning("PyAV failed on frame %d of %s: %s", frame_idx, video_path, e)
        return None


def find_video_files(dataset_dir: str, camera: str | None = None) -> dict[str, str]:
    """Find video files for each camera.

    Returns:
        Dict mapping camera_name -> video_path.
    """
    video_dir = os.path.join(dataset_dir, "videos")
    cameras = {}
    for cam_dir in sorted(os.listdir(video_dir)):
        if camera and camera not in cam_dir:
            continue
        chunk_path = os.path.join(video_dir, cam_dir, "chunk-000")
        if os.path.exists(chunk_path):
            for f in sorted(os.listdir(chunk_path)):
                if f.endswith(".mp4"):
                    cameras[cam_dir] = os.path.join(chunk_path, f)
                    break
    return cameras


def preprocess_dataset(
    dataset_dir: str,
    output_dir: str,
    config_path: str,
    camera: str | None = None,
) -> None:
    """Run the full grounding pipeline on every frame in the dataset.

    Saves grounded observations as uint8 PNG images and raw masked depth
    as float32 .npy files. Progress is tracked so the process can resume.

    Args:
        dataset_dir: Path to LeRobot dataset directory.
        output_dir: Where to save grounded observations.
        config_path: Path to pipeline.yaml.
        camera: Camera to process (None = all cameras).
    """
    from perception.grounding_pipeline import GroundingPipeline, colorize_depth

    config = load_pipeline_config(config_path)
    pipeline_cfg = config.get("pipeline", {})
    qwen_cfg = config.get("qwen_grounder", {})
    sam_cfg = config.get("sam_segmenter", {})
    depth_cfg = config.get("depth_estimator", {})

    # Use config camera if not overridden by CLI
    if camera is None:
        camera = pipeline_cfg.get("camera")

    os.makedirs(output_dir, exist_ok=True)

    # Load dataset metadata
    metadata = get_dataset_metadata(dataset_dir)
    total_frames = metadata["total_frames"]
    fps = metadata["fps"]
    logger.info("Dataset: %d total frames, %d fps", total_frames, fps)

    episodes = get_episode_boundaries(dataset_dir)
    logger.info("Episodes: %d", len(episodes))

    task_descriptions = get_task_descriptions(dataset_dir)
    episode_tasks = get_episode_task_index(dataset_dir)
    logger.info("Tasks: %s", task_descriptions)

    # Find video files
    video_files = find_video_files(dataset_dir, camera=camera)
    if not video_files:
        logger.error("No video files found for camera=%s", camera)
        return

    logger.info("Cameras: %s", list(video_files.keys()))

    # Get video dimensions from first camera
    first_video = list(video_files.values())[0]
    vid_frames, vid_width, vid_height, vid_fps = get_video_info(first_video)
    logger.info("Video: %d frames, %dx%d, %.1f fps", vid_frames, vid_width, vid_height, vid_fps)

    # Set up output directories
    grounded_dir = os.path.join(output_dir, "grounded")   # colorized masked depth PNGs
    depth_dir = os.path.join(output_dir, "depth_raw")      # raw masked depth .npy
    meta_dir = os.path.join(output_dir, "meta")             # per-frame metadata JSONs
    os.makedirs(grounded_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    # Check which frames are already processed (for resume)
    def frame_output_path(cam_short: str, frame_idx: int) -> str:
        return os.path.join(grounded_dir, f"{cam_short}_frame{frame_idx:06d}.png")

    def depth_output_path(cam_short: str, frame_idx: int) -> str:
        return os.path.join(depth_dir, f"{cam_short}_frame{frame_idx:06d}.npy")

    def meta_output_path(cam_short: str, frame_idx: int) -> str:
        return os.path.join(meta_dir, f"{cam_short}_frame{frame_idx:06d}.json")

    # Build work list: [(camera, cam_short, frame_idx, task_instruction)]
    work_items = []
    already_done = 0

    for ep in episodes:
        ep_idx = ep["episode_index"]
        ep_len = ep["length"]
        task_idx = episode_tasks.get(ep_idx, 0)
        task_desc = task_descriptions.get(task_idx, "Perform the robotic manipulation task")

        for cam_name, video_path in video_files.items():
            cam_short = cam_name.replace("observation.images.", "")
            for frame_offset in range(ep_len):
                # Global frame index for this episode
                # Sum lengths of all prior episodes
                global_frame = sum(
                    e["length"] for e in episodes if e["episode_index"] < ep_idx
                ) + frame_offset

                if os.path.exists(frame_output_path(cam_short, global_frame)):
                    already_done += 1
                    continue

                work_items.append({
                    "cam_name": cam_name,
                    "cam_short": cam_short,
                    "video_path": video_path,
                    "frame_idx": global_frame,
                    "frame_offset": frame_offset,
                    "episode_index": ep_idx,
                    "task_instruction": task_desc,
                })

    total_work = len(work_items) + already_done
    logger.info(
        "Work items: %d to process, %d already done, %d total",
        len(work_items), already_done, total_work,
    )

    if not work_items:
        logger.info("All frames already processed. Nothing to do.")
        return

    # Initialize pipeline
    pipeline = GroundingPipeline(
        qwen_model_id=qwen_cfg.get("model_id", "Qwen/Qwen3-VL-8B-Instruct"),
        sam_model_id=sam_cfg.get("model_id", "facebook/sam3"),
        depth_model_id=depth_cfg.get("model_id", "apple/DepthPro-hf"),
        depth_colormap=pipeline_cfg.get("depth_colormap", "turbo"),
        depth_vmin=pipeline_cfg.get("depth_min"),
        depth_vmax=pipeline_cfg.get("depth_max"),
        keep_all_loaded=False,  # Sequential loading to fit on single GPU
    )

    # Process frames with progress bar
    skip_count = 0
    error_log_path = os.path.join(output_dir, "errors.log")

    pbar = tqdm(
        work_items,
        desc="Grounding",
        unit="frame",
        dynamic_ncols=True,
    )

    # Group by task instruction to avoid re-grounding with different prompts
    # within the same model load cycle. Process in batches by model stage.
    # However, since keep_all_loaded=False, the pipeline handles
    # sequential loading internally. Process one frame at a time.

    for item in pbar:
        cam_short = item["cam_short"]
        frame_idx = item["frame_idx"]
        ep_idx = item["episode_index"]

        pbar.set_postfix(
            ep=ep_idx,
            frame=frame_idx,
            cam=cam_short,
            skipped=skip_count,
        )

        try:
            # Extract frame from video
            img = extract_frame(
                item["video_path"],
                item["frame_offset"],
                vid_width, vid_height, vid_fps,
            )

            if img is None:
                logger.warning(
                    "Failed to extract frame %d from %s, using blank fallback",
                    frame_idx, cam_short,
                )
                skip_count += 1
                # Save blank fallback
                blank_depth = np.zeros((vid_height, vid_width, 3), dtype=np.uint8)
                Image.fromarray(blank_depth).save(
                    frame_output_path(cam_short, frame_idx),
                )
                np.save(
                    depth_output_path(cam_short, frame_idx),
                    np.zeros((vid_height, vid_width), dtype=np.float32),
                )
                _save_frame_meta(
                    meta_output_path(cam_short, frame_idx),
                    frame_idx, ep_idx, cam_short,
                    success=False, error="Frame extraction failed",
                )
                continue

            # Run grounding pipeline
            result = pipeline.process(img, item["task_instruction"])

            # Save grounded observation (colorized masked depth)
            Image.fromarray(result.grounded_depth).save(
                frame_output_path(cam_short, frame_idx),
            )

            # Save raw masked depth
            np.save(
                depth_output_path(cam_short, frame_idx),
                result.masked_depth_raw,
            )

            # Save per-frame metadata
            _save_frame_meta(
                meta_output_path(cam_short, frame_idx),
                frame_idx, ep_idx, cam_short,
                success=result.success,
                n_objects=len(result.objects),
                n_masks=len(result.segmentation.masks),
                depth_range=[float(result.raw_depth.min()), float(result.raw_depth.max())],
                timings=result.timings,
                objects=[
                    {"role": o.role, "name": o.object_name, "bbox": o.bbox}
                    for o in result.objects
                ],
            )

        except torch.cuda.OutOfMemoryError:
            logger.error("OOM on frame %d/%s, clearing cache and skipping", frame_idx, cam_short)
            torch.cuda.empty_cache()
            gc.collect()
            skip_count += 1
            _save_frame_meta(
                meta_output_path(cam_short, frame_idx),
                frame_idx, ep_idx, cam_short,
                success=False, error="CUDA OOM",
            )
            # Save blank fallback
            blank = np.zeros((vid_height, vid_width, 3), dtype=np.uint8)
            Image.fromarray(blank).save(frame_output_path(cam_short, frame_idx))
            np.save(
                depth_output_path(cam_short, frame_idx),
                np.zeros((vid_height, vid_width), dtype=np.float32),
            )

        except Exception as e:
            logger.error("Error processing frame %d/%s: %s", frame_idx, cam_short, e)
            skip_count += 1
            with open(error_log_path, "a") as ef:
                ef.write(f"frame={frame_idx} cam={cam_short} error={e}\n")
            # Save blank fallback
            blank = np.zeros((vid_height, vid_width, 3), dtype=np.uint8)
            Image.fromarray(blank).save(frame_output_path(cam_short, frame_idx))
            np.save(
                depth_output_path(cam_short, frame_idx),
                np.zeros((vid_height, vid_width), dtype=np.float32),
            )
            _save_frame_meta(
                meta_output_path(cam_short, frame_idx),
                frame_idx, ep_idx, cam_short,
                success=False, error=str(e),
            )

    pipeline.unload_all()

    # Save preprocessing summary
    summary = {
        "dataset_dir": dataset_dir,
        "output_dir": output_dir,
        "total_frames": total_work,
        "processed": total_work - skip_count,
        "skipped": skip_count,
        "already_done_at_start": already_done,
        "cameras": list(video_files.keys()),
        "episodes": len(episodes),
    }
    summary_path = os.path.join(output_dir, "preprocessing_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Preprocessing complete: %d/%d frames processed, %d skipped",
        total_work - skip_count, total_work, skip_count,
    )
    logger.info("Summary: %s", summary_path)


def _save_frame_meta(
    path: str,
    frame_idx: int,
    episode_index: int,
    camera: str,
    success: bool = True,
    error: str = "",
    **kwargs,
) -> None:
    """Save per-frame metadata JSON."""
    meta = {
        "frame_index": frame_idx,
        "episode_index": episode_index,
        "camera": camera,
        "success": success,
        "error": error,
        **kwargs,
    }
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess LeRobot dataset with grounding pipeline",
    )
    parser.add_argument(
        "--dataset_dir", type=str, required=True,
        help="Path to LeRobot dataset directory",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Where to save grounded observations",
    )
    parser.add_argument(
        "--config", type=str,
        default="/home/synthrails/grounded_vla_training/config/pipeline.yaml",
        help="Path to pipeline.yaml",
    )
    parser.add_argument(
        "--camera", type=str, default=None,
        help="Camera to process (e.g. observation.images.cam_0). None=all",
    )
    args = parser.parse_args()

    preprocess_dataset(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        config_path=args.config,
        camera=args.camera,
    )


if __name__ == "__main__":
    main()
