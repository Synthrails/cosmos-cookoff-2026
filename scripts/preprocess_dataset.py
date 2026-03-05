"""
Offline dataset preprocessor: loads a LeRobot dataset, applies the grounding
pipeline to every frame, and saves grounded observations alongside original data.

Features:
- Resumable: skips already-processed frames (checks output dir)
- Fault-tolerant: logs errors, substitutes fallbacks, continues
- Progress bar with episode, frame count, skip count, ETA
- Uses tracking-based segmentation (Cosmos → SAM3 PCS → SAM3 Tracker Video)
- Fixes frame extraction for multi-episode videos (video offset from timestamps)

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


def get_dataset_version(dataset_dir: str) -> str:
    """Detect LeRobot dataset version from info.json."""
    info_path = os.path.join(dataset_dir, "meta", "info.json")
    with open(info_path) as f:
        info = json.load(f)
    return info.get("codebase_version", "v3.0")


def get_episode_boundaries(dataset_dir: str) -> list[dict]:
    """Load episode boundaries from metadata.

    Supports both LeRobot v3.0 (parquet in meta/episodes/) and
    v2.0 (meta/episodes.jsonl).

    Returns:
        List of dicts with keys: episode_index, length (frame count).
    """
    # v3.0: parquet files in meta/episodes/
    ep_dir = os.path.join(dataset_dir, "meta", "episodes")
    if os.path.isdir(ep_dir):
        episodes = []
        for chunk_dir in sorted(Path(ep_dir).rglob("*.parquet")):
            df = pq.read_table(str(chunk_dir)).to_pandas()
            for _, row in df.iterrows():
                episodes.append({
                    "episode_index": int(row["episode_index"]),
                    "length": int(row.get("length", row.get("total_frames", 0))),
                })
        return sorted(episodes, key=lambda e: e["episode_index"])

    # v2.0: episodes.jsonl
    jsonl_path = os.path.join(dataset_dir, "meta", "episodes.jsonl")
    if os.path.exists(jsonl_path):
        episodes = []
        with open(jsonl_path) as f:
            for line in f:
                ep = json.loads(line)
                episodes.append({
                    "episode_index": int(ep["episode_index"]),
                    "length": int(ep.get("length", 0)),
                })
        return sorted(episodes, key=lambda e: e["episode_index"])

    raise FileNotFoundError(
        f"No episode metadata found in {dataset_dir}/meta/ "
        "(expected episodes/ directory or episodes.jsonl)"
    )


def get_task_descriptions(dataset_dir: str) -> dict[int, str]:
    """Load task descriptions from metadata.

    Supports both v3.0 (tasks.parquet) and v2.0 (tasks.jsonl).

    Returns:
        Dict mapping task_index -> task description string.
    """
    # v3.0: tasks.parquet
    tasks_parquet = os.path.join(dataset_dir, "meta", "tasks.parquet")
    if os.path.exists(tasks_parquet):
        df = pq.read_table(tasks_parquet).to_pandas()
        tasks = {}
        for col in df.columns:
            if col != "task_index" and df[col].dtype == object:
                for idx, row in df.iterrows():
                    task_idx = int(row.get("task_index", idx)) if "task_index" in df.columns else int(idx)
                    tasks[task_idx] = str(row[col])
                break
        if not tasks and df.index.dtype == object:
            for i, val in enumerate(df.index):
                tasks[i] = str(val)
        if tasks:
            return tasks

    # v2.0: tasks.jsonl
    tasks_jsonl = os.path.join(dataset_dir, "meta", "tasks.jsonl")
    if os.path.exists(tasks_jsonl):
        tasks = {}
        with open(tasks_jsonl) as f:
            for line in f:
                t = json.loads(line)
                tasks[int(t["task_index"])] = t["task"]
        if tasks:
            return tasks

    return {0: "Perform the robotic manipulation task"}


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


def get_episode_video_offsets(dataset_dir: str, fps: float) -> dict[int, int]:
    """Compute video start frame for each episode from timestamps.

    Only applicable to v3.0 datasets where episodes are concatenated into
    shared video files. For v2.0 (per-episode videos), returns empty dict.

    Returns:
        Dict mapping episode_index -> video_start_frame.
    """
    ep_dir = os.path.join(dataset_dir, "meta", "episodes")
    if not os.path.isdir(ep_dir):
        return {}
    offsets = {}
    for parquet_file in sorted(Path(ep_dir).rglob("*.parquet")):
        df = pq.read_table(str(parquet_file)).to_pandas()
        for _, row in df.iterrows():
            ep_idx = int(row["episode_index"])
            if "from_timestamp" in row.index:
                from_ts = float(row["from_timestamp"])
                offsets[ep_idx] = round(from_ts * fps)
            else:
                # Fallback: sum lengths of prior episodes
                offsets[ep_idx] = None
    # Fill in any missing offsets by summing prior episode lengths
    if any(v is None for v in offsets.values()):
        episodes = get_episode_boundaries(dataset_dir)
        cumulative = 0
        for ep in episodes:
            ep_idx = ep["episode_index"]
            if offsets.get(ep_idx) is None:
                offsets[ep_idx] = cumulative
            cumulative += ep["length"]
    return offsets


def get_episode_video_map(
    dataset_dir: str, fps: float,
) -> dict[tuple[int, str], tuple[int, str]]:
    """Build a mapping from (episode_index, camera_name) -> (start_frame, video_path).

    Supports both LeRobot v3.0 and v2.0 layouts:
    - v3.0: Concatenated videos, episode metadata has file_index + from_timestamp.
    - v2.0: Per-episode videos, each episode is its own MP4 (start_frame=0).

    Returns:
        Dict mapping (episode_index, camera_name) -> (start_frame_in_file, video_path).
    """
    video_dir = os.path.join(dataset_dir, "videos")
    version = get_dataset_version(dataset_dir)
    mapping = {}

    if version >= "v3.0":
        # v3.0: read from episode parquet metadata
        ep_dir = os.path.join(dataset_dir, "meta", "episodes")
        for parquet_file in sorted(Path(ep_dir).rglob("*.parquet")):
            df = pq.read_table(str(parquet_file)).to_pandas()
            cam_names = set()
            for col in df.columns:
                if col.startswith("videos/") and col.endswith("/file_index"):
                    cam_names.add(col.split("/")[1])

            for _, row in df.iterrows():
                ep_idx = int(row["episode_index"])
                for cam_name in cam_names:
                    prefix = f"videos/{cam_name}"
                    file_idx_col = f"{prefix}/file_index"
                    from_ts_col = f"{prefix}/from_timestamp"
                    chunk_idx_col = f"{prefix}/chunk_index"

                    if file_idx_col not in row.index:
                        continue

                    file_idx = int(row[file_idx_col])
                    chunk_idx = int(row[chunk_idx_col]) if chunk_idx_col in row.index else 0
                    from_ts = float(row[from_ts_col]) if from_ts_col in row.index else 0.0

                    video_path = os.path.join(
                        video_dir, cam_name, f"chunk-{chunk_idx:03d}", f"file-{file_idx:03d}.mp4",
                    )
                    start_frame = round(from_ts * fps)
                    mapping[(ep_idx, cam_name)] = (start_frame, video_path)
    else:
        # v2.0: per-episode video files at videos/chunk-{N}/{cam}/episode_{idx}.mp4
        # Discover cameras and episodes from the video directory
        episodes = get_episode_boundaries(dataset_dir)
        info = get_dataset_metadata(dataset_dir)
        video_features = [
            k for k, v in info.get("features", {}).items()
            if v.get("dtype") == "video"
        ]
        chunks_size = info.get("chunks_size", 1000)

        for ep in episodes:
            ep_idx = ep["episode_index"]
            ep_chunk = ep_idx // chunks_size
            for cam_name in video_features:
                video_path = os.path.join(
                    video_dir, f"chunk-{ep_chunk:03d}", cam_name,
                    f"episode_{ep_idx:06d}.mp4",
                )
                mapping[(ep_idx, cam_name)] = (0, video_path)

    return mapping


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
        frame_idx: 0-based frame index into the full video.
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


def extract_episode_frames(
    video_path: str,
    start_frame: int,
    num_frames: int,
) -> list[Image.Image]:
    """Extract all frames for one episode in a single sequential video pass.

    Much faster than extracting frames one-by-one since it avoids repeated
    seeking from the start of the video.

    Args:
        video_path: Path to MP4 file.
        start_frame: First frame to extract (0-based, into the full video).
        num_frames: Number of consecutive frames to extract.

    Returns:
        List of RGB PIL Images. May be shorter than num_frames on error.
    """
    frames = []
    end_frame = start_frame + num_frames
    try:
        container = av.open(video_path)
        for i, frame in enumerate(container.decode(video=0)):
            if i < start_frame:
                continue
            if i >= end_frame:
                break
            arr = frame.to_ndarray(format="rgb24")
            frames.append(Image.fromarray(arr))
        container.close()
    except Exception as e:
        logger.warning(
            "PyAV error extracting frames %d-%d from %s: %s",
            start_frame, end_frame - 1, video_path, e,
        )
    return frames


def find_video_files(dataset_dir: str, camera: str | None = None) -> dict[str, list[str]]:
    """Find video files for each camera.

    Supports both v3.0 (videos/{cam}/chunk-{N}/file-{M}.mp4) and
    v2.0 (videos/chunk-{N}/{cam}/episode_{idx}.mp4) layouts.

    Returns:
        Dict mapping camera_name -> list of video_paths (sorted by filename).
    """
    video_dir = os.path.join(dataset_dir, "videos")
    version = get_dataset_version(dataset_dir)
    cameras = {}

    if version >= "v3.0":
        # v3.0: videos/{cam_name}/chunk-{N}/file-{M}.mp4
        for cam_dir in sorted(os.listdir(video_dir)):
            if camera and camera not in cam_dir:
                continue
            chunk_path = os.path.join(video_dir, cam_dir, "chunk-000")
            if os.path.exists(chunk_path):
                mp4s = sorted(
                    os.path.join(chunk_path, f)
                    for f in os.listdir(chunk_path)
                    if f.endswith(".mp4")
                )
                if mp4s:
                    cameras[cam_dir] = mp4s
    else:
        # v2.0: videos/chunk-{N}/{cam_name}/episode_{idx}.mp4
        # Discover cameras from info.json features
        info = get_dataset_metadata(dataset_dir)
        cam_names = [
            k for k, v in info.get("features", {}).items()
            if v.get("dtype") == "video"
        ]
        for cam_name in sorted(cam_names):
            if camera and camera not in cam_name:
                continue
            # Collect all episode mp4s across all chunks for this camera
            mp4s = []
            for chunk_dir in sorted(os.listdir(video_dir)):
                cam_path = os.path.join(video_dir, chunk_dir, cam_name)
                if os.path.isdir(cam_path):
                    mp4s.extend(
                        sorted(
                            os.path.join(cam_path, f)
                            for f in os.listdir(cam_path)
                            if f.endswith(".mp4")
                        )
                    )
            if mp4s:
                cameras[cam_name] = mp4s

    return cameras


def get_keyframe_interval(cam_short: str, tracking_cfg: dict) -> int:
    """Get the keyframe interval for a camera, respecting camera type overrides.

    Args:
        cam_short: Short camera name (e.g. "cam_0").
        tracking_cfg: The 'tracking' section from pipeline config.

    Returns:
        Keyframe interval in frames.
    """
    camera_types = tracking_cfg.get("camera_types") or {}
    cam_type = camera_types.get(cam_short, "static")
    if cam_type == "wrist":
        return tracking_cfg.get("wrist_keyframe_interval", 15)
    return tracking_cfg.get("keyframe_interval", 30)


def preprocess_dataset(
    dataset_dir: str,
    output_dir: str,
    config_path: str,
    camera: str | None = None,
    observation_mode: str | None = None,
    model_id: str | None = None,
    keep_all_loaded: bool = False,
) -> None:
    """Run the full grounding pipeline on every frame in the dataset.

    Saves grounded observations as uint8 PNG images and raw masked depth
    as float32 .npy files. Progress is tracked so the process can resume.

    Args:
        dataset_dir: Path to LeRobot dataset directory.
        output_dir: Where to save grounded observations.
        config_path: Path to pipeline.yaml.
        camera: Camera to process (None = all cameras).
        observation_mode: "depth_only" or "hybrid". Overrides config value.
        model_id: Cosmos model ID override.
        keep_all_loaded: Keep all models on GPU simultaneously.
    """
    from perception.grounding_pipeline import GroundingPipeline, colorize_depth

    config = load_pipeline_config(config_path)
    pipeline_cfg = config.get("pipeline", {})
    cosmos_cfg = config.get("cosmos_grounder", {})
    sam_cfg = config.get("sam_segmenter", {})
    depth_cfg = config.get("depth_estimator", {})
    tracking_cfg = config.get("tracking", {})

    # Use config values if not overridden by CLI
    if camera is None:
        camera = pipeline_cfg.get("camera")
    if observation_mode is None:
        observation_mode = pipeline_cfg.get("observation_mode", "depth_only")
    if model_id is None:
        model_id = cosmos_cfg.get("model_id", "nvidia/Cosmos-Reason2-8B")

    logger.info("Observation mode: %s", observation_mode)
    logger.info("Keep all models loaded: %s", keep_all_loaded)
    logger.info("Cosmos model: %s", model_id)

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

    # Compute video start offsets for each episode (fixes frame extraction bug)
    video_offsets = get_episode_video_offsets(dataset_dir, fps)
    logger.info("Episode video offsets: %s", video_offsets)

    # Build per-episode, per-camera video file + offset mapping
    video_map = get_episode_video_map(dataset_dir, fps)
    logger.info("Video map: %d episode-camera entries", len(video_map))

    # Find video files (all files per camera)
    video_files = find_video_files(dataset_dir, camera=camera)
    if not video_files:
        logger.error("No video files found for camera=%s", camera)
        return

    logger.info("Cameras: %s", {k: len(v) for k, v in video_files.items()})

    # Get video dimensions from first camera's first file
    first_video = list(video_files.values())[0][0]
    vid_frames, vid_width, vid_height, vid_fps = get_video_info(first_video)
    logger.info("Video: %d frames, %dx%d, %.1f fps", vid_frames, vid_width, vid_height, vid_fps)

    # Set up output directories
    grounded_dir = os.path.join(output_dir, "grounded")   # colorized masked depth PNGs
    depth_dir = os.path.join(output_dir, "depth_raw")      # raw masked depth .npy
    meta_dir = os.path.join(output_dir, "meta")             # per-frame metadata JSONs
    os.makedirs(grounded_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    # Output path helpers
    def frame_output_path(cam_short: str, frame_idx: int) -> str:
        return os.path.join(grounded_dir, f"{cam_short}_frame{frame_idx:06d}.png")

    def depth_output_path(cam_short: str, frame_idx: int) -> str:
        return os.path.join(depth_dir, f"{cam_short}_frame{frame_idx:06d}.npy")

    def meta_output_path(cam_short: str, frame_idx: int) -> str:
        return os.path.join(meta_dir, f"{cam_short}_frame{frame_idx:06d}.json")

    # Initialize pipeline
    pipeline = GroundingPipeline(
        cosmos_model_id=model_id,
        sam_model_id=sam_cfg.get("model_id", "facebook/sam3"),
        depth_model_id=depth_cfg.get("model_id", "depth-anything/DA3-BASE"),
        depth_colormap=pipeline_cfg.get("depth_colormap", "turbo"),
        depth_vmin=pipeline_cfg.get("depth_min"),
        depth_vmax=pipeline_cfg.get("depth_max"),
        keep_all_loaded=keep_all_loaded,
        observation_mode=observation_mode,
        tracker_score_threshold=tracking_cfg.get("score_threshold", 0.3),
    )

    skip_count = 0
    already_done = 0
    error_log_path = os.path.join(output_dir, "errors.log")

    # Quiet down noisy loggers so tqdm progress bar stays visible.
    # Errors and warnings still show; setup info was already printed above.
    _noisy_loggers = [
        "perception.cosmos_grounder", "perception.sam_segmenter",
        "perception.sam_tracker", "perception.grounding_pipeline",
        "perception.depth_estimator", "httpx", "transformers",
    ]
    _saved_levels = {}
    for name in _noisy_loggers:
        lg = logging.getLogger(name)
        _saved_levels[name] = lg.level
        lg.setLevel(logging.WARNING)

    already_done, skip_count = _preprocess_tracking(
        pipeline=pipeline,
        episodes=episodes,
        video_files=video_files,
        video_map=video_map,
        episode_tasks=episode_tasks,
        task_descriptions=task_descriptions,
        tracking_cfg=tracking_cfg,
        vid_width=vid_width,
        vid_height=vid_height,
        frame_output_path=frame_output_path,
        depth_output_path=depth_output_path,
        meta_output_path=meta_output_path,
        error_log_path=error_log_path,
    )

    # Restore log levels
    for name, level in _saved_levels.items():
        logging.getLogger(name).setLevel(level)

    pipeline.unload_all()

    total_work = total_frames * len(video_files)

    # Save preprocessing summary
    summary = {
        "dataset_dir": dataset_dir,
        "output_dir": output_dir,
        "observation_mode": observation_mode,
        "cosmos_model_id": model_id,
        "total_frames": total_work,
        "processed": total_work - skip_count - already_done,
        "skipped": skip_count,
        "already_done_at_start": already_done,
        "cameras": list(video_files.keys()),
        "episodes": len(episodes),
    }
    summary_path = os.path.join(output_dir, "preprocessing_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(
        "Preprocessing complete: %d skipped, %d already done",
        skip_count, already_done,
    )
    logger.info("Summary: %s", summary_path)


def _preprocess_tracking(
    pipeline,
    episodes,
    video_files,
    video_map,
    episode_tasks,
    task_descriptions,
    tracking_cfg,
    vid_width,
    vid_height,
    frame_output_path,
    depth_output_path,
    meta_output_path,
    error_log_path,
) -> tuple[int, int]:
    """Tracking-mode preprocessing: process episodes as video sequences.

    Returns:
        (already_done, skip_count)
    """
    already_done = 0
    skip_count = 0

    # Count total frames across all episodes and cameras for progress bar
    total_frames_all = sum(ep["length"] for ep in episodes) * len(video_files)

    # Truncate long task descriptions for the progress bar
    def _short_task(desc: str, max_len: int = 40) -> str:
        return desc if len(desc) <= max_len else desc[:max_len - 3] + "..."

    # First pass: count already-done frames for accurate resume progress
    for ep in episodes:
        ep_idx = ep["episode_index"]
        ep_len = ep["length"]
        global_frame_start = sum(
            e["length"] for e in episodes if e["episode_index"] < ep_idx
        )
        for cam_name in video_files:
            cam_short = cam_name.replace("observation.images.", "")
            if all(
                os.path.exists(frame_output_path(cam_short, global_frame_start + fo))
                for fo in range(ep_len)
            ):
                already_done += ep_len

    pbar = tqdm(
        total=total_frames_all,
        desc="Grounding (tracking)",
        unit="frame",
        dynamic_ncols=True,
        initial=already_done,
    )

    total_episodes = len(episodes) * len(video_files)
    ep_counter = 0

    for ep in episodes:
        ep_idx = ep["episode_index"]
        ep_len = ep["length"]
        task_idx = episode_tasks.get(ep_idx, 0)
        task_desc = task_descriptions.get(task_idx, "Perform the robotic manipulation task")

        # Global frame offset for this episode
        global_frame_start = sum(
            e["length"] for e in episodes if e["episode_index"] < ep_idx
        )

        for cam_name in video_files:
            cam_short = cam_name.replace("observation.images.", "")
            ep_counter += 1

            # Look up the correct video file and start frame for this episode+camera
            map_key = (ep_idx, cam_name)
            if map_key in video_map:
                video_start, video_path = video_map[map_key]
            else:
                # Fallback: first video file with global offset
                video_path = video_files[cam_name][0]
                video_start = 0
                logger.warning(
                    "No video_map entry for ep=%d cam=%s, using fallback",
                    ep_idx, cam_short,
                )

            # Check resume: skip if all frames for this episode+camera exist
            all_done = all(
                os.path.exists(frame_output_path(cam_short, global_frame_start + fo))
                for fo in range(ep_len)
            )
            if all_done:
                # already counted in initial pass
                continue

            pbar.set_postfix_str(
                f"ep={ep_idx} cam={cam_short} extracting {ep_len}f "
                f"task=\"{_short_task(task_desc)}\"",
            )

            # Extract all frames for this episode in a single video pass
            frames = extract_episode_frames(video_path, video_start, ep_len)

            if len(frames) < ep_len:
                logger.warning(
                    "Episode %d/%s: got %d/%d frames",
                    ep_idx, cam_short, len(frames), ep_len,
                )

            if not frames:
                logger.error(
                    "Episode %d/%s: no frames extracted, skipping",
                    ep_idx, cam_short,
                )
                skip_count += ep_len
                for fo in range(ep_len):
                    gf = global_frame_start + fo
                    blank = np.zeros((vid_height, vid_width, 3), dtype=np.uint8)
                    Image.fromarray(blank).save(frame_output_path(cam_short, gf))
                    np.save(
                        depth_output_path(cam_short, gf),
                        np.zeros((vid_height, vid_width), dtype=np.float32),
                    )
                    _save_frame_meta(
                        meta_output_path(cam_short, gf),
                        gf, ep_idx, cam_short,
                        success=False, error="Episode frame extraction failed",
                    )
                continue

            # Get keyframe interval for this camera type
            kf_interval = get_keyframe_interval(cam_short, tracking_cfg)
            reset_on_change = tracking_cfg.get("reset_on_object_change", True)

            try:
                pbar.set_postfix_str(
                    f"ep={ep_idx} cam={cam_short} processing {len(frames)}f "
                    f"kf={kf_interval} task=\"{_short_task(task_desc)}\"",
                )
                t0 = time.time()
                results = pipeline.process_episode(
                    frames,
                    task_desc,
                    keyframe_interval=kf_interval,
                    reset_on_object_change=reset_on_change,
                )
                elapsed = time.time() - t0

                # Save results and update progress per frame
                for fo, result in enumerate(results):
                    gf = global_frame_start + fo
                    Image.fromarray(result.grounded_depth).save(
                        frame_output_path(cam_short, gf),
                    )
                    np.save(
                        depth_output_path(cam_short, gf),
                        result.masked_depth_raw,
                    )
                    _save_frame_meta(
                        meta_output_path(cam_short, gf),
                        gf, ep_idx, cam_short,
                        success=result.success,
                        n_objects=len(result.objects),
                        n_masks=len(result.segmentation.masks),
                        depth_range=[
                            float(result.raw_depth.min()),
                            float(result.raw_depth.max()),
                        ],
                        timings=result.timings,
                        objects=[
                            {"role": o.role, "name": o.object_name, "bbox": o.bbox}
                            for o in result.objects
                        ],
                    )
                    pbar.update(1)
                    pbar.set_postfix_str(
                        f"ep={ep_idx} f={gf} cam={cam_short} "
                        f"task=\"{_short_task(task_desc)}\" "
                        f"skip={skip_count}",
                    )

                # Handle case where results < ep_len (partial extraction)
                for fo in range(len(results), ep_len):
                    gf = global_frame_start + fo
                    skip_count += 1
                    blank = np.zeros((vid_height, vid_width, 3), dtype=np.uint8)
                    Image.fromarray(blank).save(frame_output_path(cam_short, gf))
                    np.save(
                        depth_output_path(cam_short, gf),
                        np.zeros((vid_height, vid_width), dtype=np.float32),
                    )
                    _save_frame_meta(
                        meta_output_path(cam_short, gf),
                        gf, ep_idx, cam_short,
                        success=False, error="Partial episode extraction",
                    )
                    pbar.update(1)

            except torch.cuda.OutOfMemoryError:
                logger.error(
                    "OOM on episode %d/%s, clearing cache",
                    ep_idx, cam_short,
                )
                torch.cuda.empty_cache()
                gc.collect()
                skip_count += ep_len
                for fo in range(ep_len):
                    gf = global_frame_start + fo
                    if not os.path.exists(frame_output_path(cam_short, gf)):
                        blank = np.zeros((vid_height, vid_width, 3), dtype=np.uint8)
                        Image.fromarray(blank).save(frame_output_path(cam_short, gf))
                        np.save(
                            depth_output_path(cam_short, gf),
                            np.zeros((vid_height, vid_width), dtype=np.float32),
                        )
                        _save_frame_meta(
                            meta_output_path(cam_short, gf),
                            gf, ep_idx, cam_short,
                            success=False, error="CUDA OOM",
                        )
                pbar.update(ep_len)

            except Exception as e:
                logger.error(
                    "Error on episode %d/%s: %s", ep_idx, cam_short, e,
                )
                skip_count += ep_len
                with open(error_log_path, "a") as ef:
                    ef.write(f"episode={ep_idx} cam={cam_short} error={e}\n")
                for fo in range(ep_len):
                    gf = global_frame_start + fo
                    if not os.path.exists(frame_output_path(cam_short, gf)):
                        blank = np.zeros((vid_height, vid_width, 3), dtype=np.uint8)
                        Image.fromarray(blank).save(frame_output_path(cam_short, gf))
                        np.save(
                            depth_output_path(cam_short, gf),
                            np.zeros((vid_height, vid_width), dtype=np.float32),
                        )
                        _save_frame_meta(
                            meta_output_path(cam_short, gf),
                            gf, ep_idx, cam_short,
                            success=False, error=str(e),
                        )
                pbar.update(ep_len)

            # Free episode frames from memory
            del frames
            gc.collect()

    pbar.close()
    return already_done, skip_count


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
        default="config/pipeline.yaml",
        help="Path to pipeline.yaml",
    )
    parser.add_argument(
        "--camera", type=str, default=None,
        help="Camera to process (e.g. observation.images.cam_0). None=all",
    )
    parser.add_argument(
        "--observation_mode", type=str, default=None,
        choices=["depth_only", "hybrid"],
        help="Observation mode: depth_only (default) or hybrid. Overrides config.",
    )
    parser.add_argument(
        "--model_id", type=str, default=None,
        help="Cosmos model ID override (e.g. nvidia/Cosmos-Reason2-8B). Overrides config.",
    )
    parser.add_argument(
        "--keep_all_loaded", action="store_true", default=False,
        help="Keep all models loaded on GPU simultaneously (needs ~40GB). "
             "Skips load/unload cycles between pipeline stages for faster throughput.",
    )
    args = parser.parse_args()

    preprocess_dataset(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        config_path=args.config,
        camera=args.camera,
        observation_mode=args.observation_mode,
        model_id=args.model_id,
        keep_all_loaded=args.keep_all_loaded,
    )


if __name__ == "__main__":
    main()
