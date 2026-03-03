"""
Test the perception pipeline components on sample frames from the dataset.

Usage:
    python -m scripts.test_perception \
        --dataset_dir /path/to/dataset \
        --stage qwen \
        --num_frames 3

Stages: qwen, sam, depth, full, tracking
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import av
import numpy as np
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def get_video_info(video_path: str) -> tuple[int, int, int, float]:
    """Get video metadata using PyAV.

    Returns:
        (total_frames, width, height, fps)
    """
    container = av.open(video_path)
    stream = container.streams.video[0]
    total_frames = stream.frames
    width = stream.width
    height = stream.height
    fps = float(stream.average_rate)
    container.close()
    return total_frames, width, height, fps


def extract_frame_pyav(video_path: str, frame_idx: int) -> Image.Image | None:
    """Extract a single frame from a video using PyAV.

    Seeks to the target frame by decoding sequentially (reliable for AV1).

    Args:
        video_path: Path to the video file.
        frame_idx: 0-based frame index.

    Returns:
        RGB PIL Image or None if extraction fails.
    """
    try:
        container = av.open(video_path)
        stream = container.streams.video[0]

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


def extract_sample_frames(
    dataset_dir: str, num_frames: int = 3, camera: str | None = None
) -> dict[str, list[tuple[int, Image.Image]]]:
    """Extract evenly-spaced sample frames from each camera in the dataset.

    Uses PyAV for AV1 decoding.

    Args:
        dataset_dir: Path to LeRobot dataset directory.
        num_frames: Number of frames to extract per camera.
        camera: If specified, only extract from this camera. Otherwise all.

    Returns:
        Dict of camera_name -> list of (frame_index, PIL Image).
    """
    # Find video files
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

    # Get video info from first camera
    first_video = list(cameras.values())[0]
    total_frames, width, height, fps = get_video_info(first_video)
    logger.info("Video: %d frames, %dx%d, %.1f fps", total_frames, width, height, fps)

    # Calculate frame indices (evenly spaced)
    if num_frames == 1:
        indices = [total_frames // 2]
    else:
        step = max(1, total_frames // (num_frames + 1))
        indices = [step * (i + 1) for i in range(num_frames)]
        indices = [min(idx, total_frames - 1) for idx in indices]

    logger.info("Extracting frames at indices %s from %d cameras", indices, len(cameras))

    results = {}
    for cam_name, video_path in cameras.items():
        # Extract all needed frames in a single pass (much faster)
        target_set = set(indices)
        frame_map = {}
        try:
            container = av.open(video_path)
            for i, frame in enumerate(container.decode(video=0)):
                if i in target_set:
                    arr = frame.to_ndarray(format="rgb24")
                    frame_map[i] = Image.fromarray(arr)
                if i > max(indices):
                    break
            container.close()
        except Exception as e:
            logger.warning("Error reading %s: %s", cam_name, e)

        frames = [(idx, frame_map[idx]) for idx in indices if idx in frame_map]
        results[cam_name] = frames
        short = cam_name.replace("observation.images.", "")
        logger.info("  %s: extracted %d/%d frames", short, len(frames), len(indices))

    return results


def get_task_description(dataset_dir: str) -> str:
    """Read the task description from the dataset metadata."""
    import pyarrow.parquet as pq

    # Primary: read from episodes metadata (most reliable)
    ep_path = os.path.join(dataset_dir, "meta", "episodes", "chunk-000", "file-000.parquet")
    if os.path.exists(ep_path):
        df = pq.read_table(ep_path).to_pandas()
        if "tasks" in df.columns:
            tasks = df["tasks"].iloc[0]
            if hasattr(tasks, "__len__") and not isinstance(tasks, str) and len(tasks) > 0:
                return str(tasks[0])
            if isinstance(tasks, str):
                return tasks

    # Fallback: try tasks.parquet (check all columns and index)
    tasks_path = os.path.join(dataset_dir, "meta", "tasks.parquet")
    if os.path.exists(tasks_path):
        df = pq.read_table(tasks_path).to_pandas()
        # Check regular columns
        for col in df.columns:
            if col != "task_index" and df[col].dtype == object:
                val = df[col].iloc[0]
                if isinstance(val, str) and len(val) > 3:
                    return val
        # Check index (sometimes task description is stored as __index_level_0__)
        if df.index.dtype == object and len(df.index) > 0:
            val = str(df.index[0])
            if len(val) > 3:
                return val

    return "Perform the robotic manipulation task"


DEFAULT_GROUNDER_MODELS = {
    "qwen": "Qwen/Qwen3-VL-8B-Instruct",
    "cosmos": "nvidia/Cosmos-Reason2-8B",
}


def test_qwen_grounder(
    dataset_dir: str,
    output_dir: str,
    num_frames: int = 3,
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    grounder_type: str = "qwen",
) -> None:
    """Test a grounder (Qwen or Cosmos) on sample frames from all cameras."""
    from perception.grounder_factory import create_grounder
    from perception.visualize import (
        draw_bounding_boxes,
        save_grounding_visualization,
        save_multi_camera_grounding,
    )

    os.makedirs(output_dir, exist_ok=True)

    # Get task description
    task = get_task_description(dataset_dir)
    logger.info("Task description: '%s'", task)

    # Extract frames
    camera_frames = extract_sample_frames(dataset_dir, num_frames=num_frames)

    # Load grounder
    logger.info("Loading %s grounder (%s)...", grounder_type, model_id)
    t0 = time.time()
    grounder = create_grounder(grounder_type, model_id=model_id)
    logger.info("Grounder loaded in %.1fs", time.time() - t0)

    # Process each frame from each camera
    all_results = {}  # {frame_idx: {cam_name: GroundingResult}}

    cameras = sorted(camera_frames.keys())
    # Use the first camera's frame list to get shared indices
    frame_indices = [idx for idx, _ in camera_frames[cameras[0]]]

    for frame_pos, frame_idx in enumerate(frame_indices):
        logger.info("--- Frame %d (%d/%d) ---", frame_idx, frame_pos + 1, len(frame_indices))
        frame_results = {}
        frame_images = {}

        for cam_name in cameras:
            cam_short = cam_name.replace("observation.images.", "")
            img = camera_frames[cam_name][frame_pos][1]
            frame_images[cam_name] = img

            logger.info("  Grounding %s ...", cam_short)
            t1 = time.time()
            result = grounder.ground(img, task)
            elapsed = time.time() - t1

            frame_results[cam_name] = result

            if result.success:
                logger.info(
                    "  %s: %d objects detected in %.1fs",
                    cam_short, len(result.objects), elapsed,
                )
                for obj in result.objects:
                    logger.info(
                        "    %s: %s  bbox=[%d,%d,%d,%d]",
                        obj.role, obj.object_name,
                        int(obj.bbox[0]), int(obj.bbox[1]),
                        int(obj.bbox[2]), int(obj.bbox[3]),
                    )
            else:
                logger.warning("  %s: FAILED - %s", cam_short, result.error_message)
                logger.warning("  Raw response: %s", result.raw_response[:500])

            # Save individual camera visualization
            vis_path = os.path.join(
                output_dir, f"qwen_frame{frame_idx:04d}_{cam_short}.png"
            )
            save_grounding_visualization(
                img, result, vis_path,
                title=f"Frame {frame_idx} | {cam_short} | Task: {task}",
            )

        # Save multi-camera grid for this frame
        grid_path = os.path.join(output_dir, f"qwen_frame{frame_idx:04d}_all_cameras.png")
        save_multi_camera_grounding(
            frame_images, frame_results, grid_path,
            title=f"Frame {frame_idx} | Task: {task}",
        )
        logger.info("  Saved multi-camera grid: %s", grid_path)

        all_results[frame_idx] = frame_results

    # Save raw results as JSON for downstream testing
    json_results = {}
    for frame_idx, frame_results in all_results.items():
        json_results[str(frame_idx)] = {}
        for cam, result in frame_results.items():
            json_results[str(frame_idx)][cam] = {
                "success": result.success,
                "objects": [
                    {
                        "role": o.role,
                        "object_name": o.object_name,
                        "bbox": [round(b, 1) for b in o.bbox],
                    }
                    for o in result.objects
                ],
                "raw_response": result.raw_response,
            }

    json_path = os.path.join(output_dir, "qwen_results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    logger.info("Saved raw results to %s", json_path)

    # Cleanup
    grounder.unload()
    logger.info("Done. Visualizations saved to %s", output_dir)


def test_sam_segmenter(
    dataset_dir: str,
    output_dir: str,
    num_frames: int = 3,
    qwen_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    grounder_type: str = "qwen",
) -> None:
    """Test SAM3 segmenter: run grounder first to get boxes, then SAM3 for masks.

    Loads grounder, gets bounding boxes, unloads grounder, loads SAM3, segments.
    This sequential loading fits both models on one GPU.
    """
    from perception.grounder_factory import create_grounder
    from perception.sam_segmenter import SAMSegmenter
    from perception.visualize import (
        save_grounding_visualization,
        save_segmentation_visualization,
    )

    os.makedirs(output_dir, exist_ok=True)

    task = get_task_description(dataset_dir)
    logger.info("Task: '%s'", task)

    # Extract frames
    camera_frames = extract_sample_frames(dataset_dir, num_frames=num_frames)
    cameras = sorted(camera_frames.keys())
    frame_indices = [idx for idx, _ in camera_frames[cameras[0]]]

    # --- Phase 1: Grounding ---
    logger.info("=== Phase 1: %s Grounding ===", grounder_type)
    grounder = create_grounder(grounder_type, model_id=qwen_model_id)

    grounding_results = {}  # {frame_idx: {cam: GroundingResult}}
    frame_images = {}       # {frame_idx: {cam: PIL.Image}}

    for frame_pos, frame_idx in enumerate(frame_indices):
        logger.info("--- Grounding frame %d (%d/%d) ---", frame_idx, frame_pos + 1, len(frame_indices))
        grounding_results[frame_idx] = {}
        frame_images[frame_idx] = {}

        for cam_name in cameras:
            cam_short = cam_name.replace("observation.images.", "")
            img = camera_frames[cam_name][frame_pos][1]
            frame_images[frame_idx][cam_name] = img

            result = grounder.ground(img, task)
            grounding_results[frame_idx][cam_name] = result
            n = len(result.objects) if result.success else 0
            logger.info("  %s: %d objects", cam_short, n)

    grounder.unload()
    logger.info("Qwen unloaded")

    # --- Phase 2: SAM3 segmentation ---
    logger.info("=== Phase 2: SAM3 Segmentation ===")
    segmenter = SAMSegmenter()

    for frame_idx in frame_indices:
        logger.info("--- Segmenting frame %d ---", frame_idx)

        for cam_name in cameras:
            cam_short = cam_name.replace("observation.images.", "")
            img = frame_images[frame_idx][cam_name]
            grounding = grounding_results[frame_idx][cam_name]

            if not grounding.success or not grounding.objects:
                logger.warning("  %s: Skipping (no grounding)", cam_short)
                continue

            t0 = time.time()
            seg_result = segmenter.segment(img, grounding.objects)
            elapsed = time.time() - t0

            n_masks = len(seg_result.masks)
            logger.info("  %s: %d masks in %.1fs", cam_short, n_masks, elapsed)
            for m in seg_result.masks:
                pixels = m.mask.sum()
                logger.info(
                    "    %s: %s  score=%.2f  pixels=%d",
                    m.role, m.object_name, m.score, pixels,
                )

            # Save visualization
            vis_path = os.path.join(
                output_dir, f"sam_frame{frame_idx:04d}_{cam_short}.png"
            )
            save_segmentation_visualization(
                img, seg_result, vis_path,
                title=f"Frame {frame_idx} | {cam_short} | SAM3 Segmentation",
            )

    segmenter.unload()
    logger.info("SAM3 unloaded. Visualizations saved to %s", output_dir)


def test_depth_estimator(
    dataset_dir: str,
    output_dir: str,
    num_frames: int = 3,
    depth_model_id: str = "depth-anything/DA3-BASE",
) -> None:
    """Test a depth estimator on sample frames."""
    from perception.depth_estimator import DepthEstimator
    from perception.visualize import save_depth_visualization

    os.makedirs(output_dir, exist_ok=True)

    camera_frames = extract_sample_frames(dataset_dir, num_frames=num_frames)
    cameras = sorted(camera_frames.keys())

    logger.info("=== Loading depth estimator: %s ===", depth_model_id)
    estimator = DepthEstimator(model_id=depth_model_id)

    # Short label for visualization titles
    depth_label = depth_model_id.split("/")[-1]

    for cam_name in cameras:
        cam_short = cam_name.replace("observation.images.", "")
        for frame_idx, img in camera_frames[cam_name]:
            logger.info("Estimating depth: frame %d, %s ...", frame_idx, cam_short)
            t0 = time.time()
            depth = estimator.estimate(img)
            elapsed = time.time() - t0

            logger.info(
                "  Depth range: [%.3f, %.3f], shape=%s, time=%.1fs",
                depth.min(), depth.max(), depth.shape, elapsed,
            )

            vis_path = os.path.join(
                output_dir, f"depth_frame{frame_idx:04d}_{cam_short}.png",
            )
            save_depth_visualization(
                img, depth, vis_path,
                title=f"Frame {frame_idx} | {cam_short} | {depth_label}",
            )
            logger.info("  Saved: %s", vis_path)

    estimator.unload()
    logger.info("Done. Depth visualizations saved to %s", output_dir)


def test_full_pipeline(
    dataset_dir: str,
    output_dir: str,
    num_frames: int = 3,
    qwen_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    observation_mode: str = "depth_only",
    depth_model_id: str = "depth-anything/DA3-BASE",
    grounder_type: str = "qwen",
) -> None:
    """Test the full grounding pipeline (Grounder → SAM3 → Depth)."""
    from perception.grounding_pipeline import GroundingPipeline
    from perception.visualize import save_full_pipeline_visualization

    os.makedirs(output_dir, exist_ok=True)

    task = get_task_description(dataset_dir)
    logger.info("Task: '%s'", task)
    logger.info("Grounder: %s (%s)", grounder_type, qwen_model_id)
    logger.info("Observation mode: %s", observation_mode)
    logger.info("Depth model: %s", depth_model_id)

    camera_frames = extract_sample_frames(dataset_dir, num_frames=num_frames)
    cameras = sorted(camera_frames.keys())

    pipeline = GroundingPipeline(
        grounder_type=grounder_type,
        grounder_model_id=qwen_model_id,
        depth_model_id=depth_model_id,
        observation_mode=observation_mode,
    )

    for cam_name in cameras:
        cam_short = cam_name.replace("observation.images.", "")
        for frame_idx, img in camera_frames[cam_name]:
            logger.info("=== Full pipeline: frame %d, %s ===", frame_idx, cam_short)
            t0 = time.time()
            result = pipeline.process(img, task)
            total = time.time() - t0

            logger.info(
                "  Objects: %d, Masks: %d, Depth: [%.2f, %.2f]m, Total: %.1fs",
                len(result.objects),
                len(result.segmentation.masks),
                result.raw_depth.min(),
                result.raw_depth.max(),
                total,
            )

            # Build per-frame title showing detected objects
            if result.objects:
                obj_names = ", ".join(
                    f"{o.object_name} ({o.role})" for o in result.objects
                )
                title = f"Frame {frame_idx} | {cam_short} | Detected: {obj_names}"
            else:
                title = f"Frame {frame_idx} | {cam_short} | No objects detected"

            vis_path = os.path.join(
                output_dir, f"full_frame{frame_idx:04d}_{cam_short}.png",
            )
            save_full_pipeline_visualization(
                img, result, vis_path,
                title=title,
                observation_mode=observation_mode,
                task_instruction=task,
            )
            logger.info("  Saved: %s", vis_path)

            # Also save the raw grounded observation as standalone image
            obs_path = os.path.join(
                output_dir, f"grounded_frame{frame_idx:04d}_{cam_short}.png",
            )
            Image.fromarray(result.grounded_depth).save(obs_path)

    pipeline.unload_all()
    logger.info("Done. Full pipeline visualizations saved to %s", output_dir)


def test_tracking(
    dataset_dir: str,
    output_dir: str,
    episode_index: int = 0,
    qwen_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    observation_mode: str = "depth_only",
    depth_model_id: str = "depth-anything/DA3-BASE",
    keyframe_interval: int = 30,
    max_frames: int | None = None,
    camera: str | None = None,
    grounder_type: str = "qwen",
) -> None:
    """Test SAM3 Video tracking on one episode.

    Extracts frames from a single episode, runs pipeline.process_episode(),
    and saves per-frame grounded observation PNGs + a tracking summary.
    """
    import pyarrow.parquet as pq

    from perception.grounding_pipeline import GroundingPipeline

    os.makedirs(output_dir, exist_ok=True)

    task = get_task_description(dataset_dir)
    logger.info("Task: '%s'", task)
    logger.info("Episode: %d, keyframe_interval: %d", episode_index, keyframe_interval)

    # Get dataset metadata
    info_path = os.path.join(dataset_dir, "meta", "info.json")
    with open(info_path) as f:
        metadata = json.load(f)
    fps = metadata["fps"]

    # Get episode boundaries
    ep_dir = os.path.join(dataset_dir, "meta", "episodes")
    episodes = []
    for pf in sorted(Path(ep_dir).rglob("*.parquet")):
        df = pq.read_table(str(pf)).to_pandas()
        for _, row in df.iterrows():
            episodes.append({
                "episode_index": int(row["episode_index"]),
                "length": int(row.get("length", row.get("total_frames", 0))),
            })
    episodes.sort(key=lambda e: e["episode_index"])

    # Find the target episode
    ep_info = None
    for ep in episodes:
        if ep["episode_index"] == episode_index:
            ep_info = ep
            break
    if ep_info is None:
        logger.error("Episode %d not found", episode_index)
        return

    ep_len = ep_info["length"]
    if max_frames is not None:
        ep_len = min(ep_len, max_frames)
    logger.info("Episode %d: %d frames (using %d)", episode_index, ep_info["length"], ep_len)

    # Compute video start offset for this episode
    video_start = 0
    for pf in sorted(Path(ep_dir).rglob("*.parquet")):
        df = pq.read_table(str(pf)).to_pandas()
        for _, row in df.iterrows():
            if int(row["episode_index"]) == episode_index:
                if "from_timestamp" in row.index:
                    video_start = round(float(row["from_timestamp"]) * fps)
                else:
                    video_start = sum(
                        e["length"] for e in episodes
                        if e["episode_index"] < episode_index
                    )
                break

    logger.info("Video start frame: %d", video_start)

    # Find video files
    video_dir = os.path.join(dataset_dir, "videos")
    video_files = {}
    for cam_dir in sorted(os.listdir(video_dir)):
        if camera and camera not in cam_dir:
            continue
        chunk_path = os.path.join(video_dir, cam_dir, "chunk-000")
        if os.path.exists(chunk_path):
            for f in sorted(os.listdir(chunk_path)):
                if f.endswith(".mp4"):
                    video_files[cam_dir] = os.path.join(chunk_path, f)
                    break

    if not video_files:
        logger.error("No video files found")
        return

    # Use first camera only for test
    cam_name = list(video_files.keys())[0]
    cam_short = cam_name.replace("observation.images.", "")
    video_path = video_files[cam_name]
    logger.info("Testing on camera: %s", cam_short)

    # Extract episode frames
    logger.info("Extracting %d frames from video (offset %d)...", ep_len, video_start)
    from scripts.preprocess_dataset import extract_episode_frames
    frames = extract_episode_frames(video_path, video_start, ep_len)
    logger.info("Extracted %d frames", len(frames))

    if not frames:
        logger.error("No frames extracted")
        return

    # Run tracking pipeline
    pipeline = GroundingPipeline(
        grounder_type=grounder_type,
        grounder_model_id=qwen_model_id,
        depth_model_id=depth_model_id,
        observation_mode=observation_mode,
        segmentation_mode="tracking",
    )

    logger.info("Running process_episode (%d frames, kf_interval=%d)...", len(frames), keyframe_interval)
    t0 = time.time()
    results = pipeline.process_episode(
        frames,
        task,
        keyframe_interval=keyframe_interval,
        role_search_interval=keyframe_interval,
    )
    total_time = time.time() - t0

    logger.info(
        "Tracking complete: %d frames in %.1fs (%.2fs/frame)",
        len(results), total_time, total_time / max(len(results), 1),
    )

    # Save results
    summary_data = {
        "episode_index": episode_index,
        "camera": cam_short,
        "num_frames": len(results),
        "keyframe_interval": keyframe_interval,
        "qwen_model_id": qwen_model_id,
        "depth_model_id": depth_model_id,
        "observation_mode": observation_mode,
        "total_time_s": round(total_time, 1),
        "time_per_frame_s": round(total_time / max(len(results), 1), 3),
        "task": task,
        "per_frame": [],
    }

    for i, result in enumerate(results):
        # Save grounded observation PNG
        obs_path = os.path.join(
            output_dir, f"tracking_ep{episode_index:02d}_f{i:04d}_{cam_short}.png",
        )
        Image.fromarray(result.grounded_depth).save(obs_path)

        n_masks = len(result.segmentation.masks)
        n_objects = len(result.objects)
        summary_data["per_frame"].append({
            "frame": i,
            "n_objects": n_objects,
            "n_masks": n_masks,
            "objects": [
                {"role": o.role, "name": o.object_name}
                for o in result.objects
            ],
            "mask_scores": [
                round(m.score, 3) for m in result.segmentation.masks
            ],
        })

        if i % 10 == 0:
            logger.info(
                "  Frame %d/%d: %d objects, %d masks",
                i, len(results), n_objects, n_masks,
            )

    # Save also a few frames as visualization panels
    from perception.visualize import save_full_pipeline_visualization
    viz_indices = [0, len(results) // 4, len(results) // 2, 3 * len(results) // 4, len(results) - 1]
    viz_indices = sorted(set(min(idx, len(results) - 1) for idx in viz_indices))
    for idx in viz_indices:
        vis_path = os.path.join(
            output_dir, f"tracking_viz_ep{episode_index:02d}_f{idx:04d}_{cam_short}.png",
        )
        save_full_pipeline_visualization(
            frames[idx], results[idx], vis_path,
            title=f"Tracking | Ep {episode_index} | Frame {idx}/{len(results)} | {cam_short}",
            observation_mode=observation_mode,
            task_instruction=task,
        )

    # Save summary JSON
    summary_path = os.path.join(output_dir, "tracking_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary_data, f, indent=2)

    pipeline.unload_all()

    logger.info("Tracking test complete. Results saved to %s", output_dir)
    logger.info("Summary: %s", summary_path)


def main():
    parser = argparse.ArgumentParser(description="Test perception pipeline stages")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument(
        "--output_dir", type=str,
        default="/home/synthrails/grounded_vla_training/outputs/perception_test",
    )
    parser.add_argument(
        "--stage", type=str, default="qwen",
        choices=["qwen", "sam", "depth", "full", "tracking"],
    )
    parser.add_argument("--num_frames", type=int, default=3)
    parser.add_argument(
        "--grounder", type=str, default="qwen",
        choices=["qwen", "cosmos"],
        help="Grounder VLM: 'qwen' (Qwen3-VL) or 'cosmos' (Cosmos Reason 2)",
    )
    parser.add_argument(
        "--model_id", type=str, default=None,
        help="Grounder model ID (default: auto from --grounder)",
    )
    parser.add_argument(
        "--observation_mode", type=str, default="hybrid",
        choices=["depth_only", "hybrid"],
        help="Observation mode for full/tracking pipeline: depth_only or hybrid",
    )
    parser.add_argument(
        "--episode", type=int, default=0,
        help="Episode index for tracking test (default: 0)",
    )
    parser.add_argument(
        "--keyframe_interval", type=int, default=30,
        help="Keyframe interval for tracking test (default: 30)",
    )
    parser.add_argument(
        "--max_frames", type=int, default=None,
        help="Max frames to process for tracking test (default: all)",
    )
    parser.add_argument(
        "--depth_model_id", type=str, default="depth-anything/DA3-BASE",
        help="Depth model: 'depth-anything/DA3-BASE', 'depth-anything/DA3-LARGE', etc.",
    )
    parser.add_argument(
        "--camera", type=str, default=None,
        help="Camera substring filter for tracking test (e.g. 'cam_overhead'). Default: None (first camera).",
    )
    args = parser.parse_args()

    # Resolve default model_id based on grounder type
    if args.model_id is None:
        args.model_id = DEFAULT_GROUNDER_MODELS[args.grounder]

    # Append timestamp subdirectory so each run is easy to find
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.output_dir = os.path.join(args.output_dir, f"{args.stage}_{timestamp}")
    logger.info("Output directory: %s", args.output_dir)

    if args.stage == "qwen":
        test_qwen_grounder(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            num_frames=args.num_frames,
            model_id=args.model_id,
            grounder_type=args.grounder,
        )
    elif args.stage == "sam":
        test_sam_segmenter(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            num_frames=args.num_frames,
            qwen_model_id=args.model_id,
            grounder_type=args.grounder,
        )
    elif args.stage == "depth":
        test_depth_estimator(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            num_frames=args.num_frames,
            depth_model_id=args.depth_model_id,
        )
    elif args.stage == "full":
        test_full_pipeline(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            num_frames=args.num_frames,
            qwen_model_id=args.model_id,
            observation_mode=args.observation_mode,
            depth_model_id=args.depth_model_id,
            grounder_type=args.grounder,
        )
    elif args.stage == "tracking":
        test_tracking(
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            episode_index=args.episode,
            qwen_model_id=args.model_id,
            observation_mode=args.observation_mode,
            depth_model_id=args.depth_model_id,
            keyframe_interval=args.keyframe_interval,
            max_frames=args.max_frames,
            camera=args.camera,
            grounder_type=args.grounder,
        )


if __name__ == "__main__":
    main()
