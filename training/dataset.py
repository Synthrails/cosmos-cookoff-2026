"""
Grounded VLA Dataset: PyTorch Dataset that loads preprocessed grounded
observations and serves them in Pi-0's expected format.

Handles:
- Grounded depth images (colorized masked depth) as observations
- Continuous action chunk trajectories as targets
- Language instructions per episode
- Proprioceptive state (joint positions)
- Proper collate function for variable-length episodes with padding
"""

import json
import logging
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)


class GroundedVLADataset(Dataset):
    """PyTorch Dataset for grounded VLA training with Pi-0.

    Each sample returns:
        - observation: [3, H, W] float32 normalized grounded depth image
        - action_chunk: [chunk_size, action_dim] float32 action trajectory
        - action_mask: [chunk_size] bool, True for valid timesteps
        - state: [state_dim] float32 proprioceptive state
        - instruction: str, natural language task instruction

    Usage:
        dataset = GroundedVLADataset(
            preprocessed_dir="/path/to/preprocessed",
            dataset_dir="/path/to/lerobot/dataset",
            action_chunk_size=50,
        )
        sample = dataset[0]
    """

    def __init__(
        self,
        preprocessed_dir: str,
        dataset_dir: str,
        action_chunk_size: int = 50,
        cameras: list[str] | None = None,
        image_size: tuple[int, int] = (224, 224),
        normalize_actions: bool = True,
        normalize_states: bool = True,
    ):
        """Initialize the dataset.

        Args:
            preprocessed_dir: Directory with grounded observations from preprocessor.
            dataset_dir: Original LeRobot dataset directory.
            action_chunk_size: Number of future action steps per sample.
            cameras: Which cameras to use. None = first available.
            image_size: (H, W) to resize grounded observations for the model.
            normalize_actions: Normalize actions to [-1, 1] using dataset stats.
            normalize_states: Normalize states to [-1, 1] using dataset stats.
        """
        self.preprocessed_dir = preprocessed_dir
        self.dataset_dir = dataset_dir
        self.action_chunk_size = action_chunk_size
        self.image_size = image_size
        self.normalize_actions = normalize_actions
        self.normalize_states = normalize_states

        # Image transform: resize + to tensor + normalize to [0, 1]
        self.image_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),  # [0, 255] uint8 -> [0, 1] float32
        ])

        # Load dataset metadata
        self._load_metadata()

        # Determine camera
        self._setup_cameras(cameras)

        # Load tabular data (states, actions, episode/frame indices)
        self._load_tabular_data()

        # Load normalization stats
        if self.normalize_actions or self.normalize_states:
            self._load_stats()

        # Build valid sample indices
        self._build_sample_index()

        logger.info(
            "GroundedVLADataset: %d samples, %d episodes, "
            "action_dim=%d, state_dim=%d, chunk_size=%d, cameras=%s",
            len(self.samples), self.n_episodes,
            self.action_dim, self.state_dim,
            self.action_chunk_size, self.camera_name,
        )

    def _load_metadata(self) -> None:
        """Load info.json from the dataset."""
        info_path = os.path.join(self.dataset_dir, "meta", "info.json")
        with open(info_path) as f:
            self.info = json.load(f)

        self.fps = self.info["fps"]
        self.total_frames = self.info["total_frames"]

        # Get feature dimensions
        features = self.info["features"]
        self.action_dim = features["action"]["shape"][0]
        self.state_dim = features["observation.state"]["shape"][0]

    def _setup_cameras(self, cameras: list[str] | None) -> None:
        """Determine which camera's grounded observations to use."""
        grounded_dir = os.path.join(self.preprocessed_dir, "grounded")
        available_files = os.listdir(grounded_dir) if os.path.exists(grounded_dir) else []

        # Extract camera names from filenames like "cam_0_frame000000.png"
        available_cams = set()
        for f in available_files:
            if f.endswith(".png"):
                # cam_0_frame000000.png -> cam_0
                parts = f.rsplit("_frame", 1)
                if len(parts) == 2:
                    available_cams.add(parts[0])

        if cameras:
            # Use first matching camera
            for cam in cameras:
                cam_short = cam.replace("observation.images.", "")
                if cam_short in available_cams:
                    self.camera_name = cam_short
                    return
            logger.warning(
                "None of requested cameras %s found. Available: %s",
                cameras, available_cams,
            )

        # Use first available
        if available_cams:
            self.camera_name = sorted(available_cams)[0]
        else:
            self.camera_name = "cam_0"
            logger.warning("No preprocessed observations found, defaulting to cam_0")

        logger.info("Using camera: %s", self.camera_name)

    def _load_tabular_data(self) -> None:
        """Load actions, states, and indices from data parquet files."""
        data_dir = os.path.join(self.dataset_dir, "data")
        all_dfs = []

        for parquet_file in sorted(Path(data_dir).rglob("*.parquet")):
            df = pq.read_table(str(parquet_file)).to_pandas()
            all_dfs.append(df)

        if not all_dfs:
            raise FileNotFoundError(f"No parquet files found in {data_dir}")

        import pandas as pd
        self.data_df = pd.concat(all_dfs, ignore_index=True)
        self.data_df = self.data_df.sort_values("index").reset_index(drop=True)

        # Extract numpy arrays for fast access
        action_cols = [c for c in self.data_df.columns if c.startswith("action")]
        if "action" in self.data_df.columns and isinstance(self.data_df["action"].iloc[0], (list, np.ndarray)):
            # Actions stored as array column
            self.actions = np.stack(self.data_df["action"].values).astype(np.float32)
        else:
            # Actions in separate columns
            self.actions = self.data_df[sorted(action_cols)].values.astype(np.float32)

        state_cols = [c for c in self.data_df.columns if c.startswith("observation.state")]
        if "observation.state" in self.data_df.columns and isinstance(
            self.data_df["observation.state"].iloc[0], (list, np.ndarray)
        ):
            self.states = np.stack(self.data_df["observation.state"].values).astype(np.float32)
        else:
            self.states = self.data_df[sorted(state_cols)].values.astype(np.float32)

        self.episode_indices = self.data_df["episode_index"].values.astype(np.int64)
        self.frame_indices = self.data_df["frame_index"].values.astype(np.int64)
        self.global_indices = self.data_df["index"].values.astype(np.int64)

        # Load task descriptions
        self.task_descriptions = self._load_task_descriptions()

        # Build episode -> frame range mapping
        self.episode_ranges = {}
        for ep_idx in np.unique(self.episode_indices):
            mask = self.episode_indices == ep_idx
            indices = np.where(mask)[0]
            self.episode_ranges[int(ep_idx)] = (int(indices[0]), int(indices[-1]))

        self.n_episodes = len(self.episode_ranges)

    def _load_task_descriptions(self) -> dict[int, str]:
        """Load task descriptions and map episode -> instruction."""
        tasks_path = os.path.join(self.dataset_dir, "meta", "tasks.parquet")
        task_map = {0: "Perform the robotic manipulation task"}

        if os.path.exists(tasks_path):
            df = pq.read_table(tasks_path).to_pandas()
            for col in df.columns:
                if col != "task_index" and df[col].dtype == object:
                    for idx, row in df.iterrows():
                        t_idx = int(row.get("task_index", idx)) if "task_index" in df.columns else int(idx)
                        task_map[t_idx] = str(row[col])
                    break
            if not task_map or all(v == "" for v in task_map.values()):
                if df.index.dtype == object:
                    for i, val in enumerate(df.index):
                        task_map[i] = str(val)

        # Map episode_index -> task description
        self.episode_instructions = {}
        if "task_index" in self.data_df.columns:
            for ep_idx in np.unique(self.episode_indices):
                mask = self.episode_indices == ep_idx
                task_idx = int(self.data_df.loc[mask, "task_index"].iloc[0])
                self.episode_instructions[int(ep_idx)] = task_map.get(
                    task_idx, "Perform the robotic manipulation task"
                )
        else:
            for ep_idx in np.unique(self.episode_indices):
                self.episode_instructions[int(ep_idx)] = task_map.get(
                    0, "Perform the robotic manipulation task"
                )

        return task_map

    def _load_stats(self) -> None:
        """Load normalization statistics from stats.json."""
        stats_path = os.path.join(self.dataset_dir, "meta", "stats.json")

        if os.path.exists(stats_path):
            with open(stats_path) as f:
                stats = json.load(f)

            if "action" in stats:
                self.action_min = np.array(stats["action"]["min"], dtype=np.float32)
                self.action_max = np.array(stats["action"]["max"], dtype=np.float32)
            else:
                self._compute_action_stats()

            if "observation.state" in stats:
                self.state_min = np.array(stats["observation.state"]["min"], dtype=np.float32)
                self.state_max = np.array(stats["observation.state"]["max"], dtype=np.float32)
            else:
                self._compute_state_stats()
        else:
            self._compute_action_stats()
            self._compute_state_stats()

    def _compute_action_stats(self) -> None:
        """Compute action normalization stats from data."""
        self.action_min = self.actions.min(axis=0)
        self.action_max = self.actions.max(axis=0)

    def _compute_state_stats(self) -> None:
        """Compute state normalization stats from data."""
        self.state_min = self.states.min(axis=0)
        self.state_max = self.states.max(axis=0)

    def _normalize(self, values: np.ndarray, vmin: np.ndarray, vmax: np.ndarray) -> np.ndarray:
        """Normalize values to [-1, 1] range."""
        range_ = vmax - vmin
        range_ = np.where(range_ < 1e-6, 1.0, range_)  # Avoid division by zero
        return 2.0 * (values - vmin) / range_ - 1.0

    def _build_sample_index(self) -> None:
        """Build index of valid (frame, episode) pairs.

        Each sample is a frame that has a grounded observation file
        and at least 1 future action step.
        """
        grounded_dir = os.path.join(self.preprocessed_dir, "grounded")
        self.samples = []

        for ep_idx, (start, end) in self.episode_ranges.items():
            for data_idx in range(start, end + 1):
                global_frame = int(self.global_indices[data_idx])

                # Check if grounded observation exists
                obs_path = os.path.join(
                    grounded_dir,
                    f"{self.camera_name}_frame{global_frame:06d}.png",
                )
                if not os.path.exists(obs_path):
                    continue

                self.samples.append({
                    "data_idx": data_idx,
                    "global_frame": global_frame,
                    "episode_index": ep_idx,
                    "obs_path": obs_path,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample_info = self.samples[idx]
        data_idx = sample_info["data_idx"]
        ep_idx = sample_info["episode_index"]
        ep_start, ep_end = self.episode_ranges[ep_idx]

        # --- Load grounded observation image ---
        obs_img = Image.open(sample_info["obs_path"]).convert("RGB")
        observation = self.image_transform(obs_img)  # [3, H, W] float32

        # --- Get current state ---
        state = self.states[data_idx].copy()
        if self.normalize_states:
            state = self._normalize(state, self.state_min, self.state_max)
        state = torch.from_numpy(state)

        # --- Build action chunk (current + future actions) ---
        chunk_start = data_idx
        chunk_end = min(data_idx + self.action_chunk_size, ep_end + 1)
        actual_chunk = self.actions[chunk_start:chunk_end].copy()

        if self.normalize_actions:
            actual_chunk = self._normalize(actual_chunk, self.action_min, self.action_max)

        # Pad to action_chunk_size if needed
        actual_len = len(actual_chunk)
        if actual_len < self.action_chunk_size:
            padding = np.zeros(
                (self.action_chunk_size - actual_len, self.action_dim),
                dtype=np.float32,
            )
            actual_chunk = np.concatenate([actual_chunk, padding], axis=0)

        action_chunk = torch.from_numpy(actual_chunk)

        # Mask: True for valid timesteps, False for padding
        action_mask = torch.zeros(self.action_chunk_size, dtype=torch.bool)
        action_mask[:actual_len] = True

        # --- Task instruction ---
        instruction = self.episode_instructions.get(
            ep_idx, "Perform the robotic manipulation task"
        )

        return {
            "observation": observation,           # [3, H, W]
            "action_chunk": action_chunk,         # [chunk_size, action_dim]
            "action_mask": action_mask,           # [chunk_size]
            "state": state,                       # [state_dim]
            "instruction": instruction,           # str
            "episode_index": ep_idx,
            "frame_index": sample_info["global_frame"],
        }

    def get_stats(self) -> dict:
        """Return dataset statistics for logging."""
        return {
            "num_samples": len(self.samples),
            "num_episodes": self.n_episodes,
            "action_dim": self.action_dim,
            "state_dim": self.state_dim,
            "action_chunk_size": self.action_chunk_size,
            "image_size": self.image_size,
            "camera": self.camera_name,
            "fps": self.fps,
        }


def grounded_vla_collate_fn(batch: list[dict]) -> dict:
    """Custom collate function for GroundedVLADataset.

    Handles variable-length string fields (instructions) alongside tensors.

    Args:
        batch: List of sample dicts from __getitem__.

    Returns:
        Batched dict with stacked tensors and list of strings.
    """
    return {
        "observation": torch.stack([s["observation"] for s in batch]),
        "action_chunk": torch.stack([s["action_chunk"] for s in batch]),
        "action_mask": torch.stack([s["action_mask"] for s in batch]),
        "state": torch.stack([s["state"] for s in batch]),
        "instruction": [s["instruction"] for s in batch],
        "episode_index": torch.tensor([s["episode_index"] for s in batch]),
        "frame_index": torch.tensor([s["frame_index"] for s in batch]),
    }
