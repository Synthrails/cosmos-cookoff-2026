# Grounded VLA Training

A pipeline for training Vision-Language-Action (VLA) models using grounded perception. Raw RGB robot camera feeds are transformed into **grounded observations** — colorized masked depth maps that highlight only task-relevant objects — then used to fine-tune [Pi-0](https://www.physicalintelligence.company/blog/pi0) with LoRA adapters via flow matching.

## Architecture

```
RGB Frame + Task Instruction
        │
        ▼
┌──────────────────┐
│  Qwen3-VL (8B)   │  → Detect objects by role (Effector / Target / Receptacle)
│  Object Grounder  │     Output: bounding boxes in pixel coords
│  (2B or 8B)       │     2B: ~3s, 8B: ~5s per frame
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  SAM3             │  → Precise instance segmentation
│  Segmenter or     │     per_frame: box-prompted (2-3s/frame)
│  SAM3 Video       │     tracking: text-prompted streaming (0.1-0.3s/frame)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Depth Pro        │  → Metric depth estimation (meters)
│  Depth Estimator  │     Output: [H, W] float32 depth map
└────────┬─────────┘
         │
         ▼
   Apply masks → zero out background depth
         │
         ▼
   Colorize (turbo colormap) → [H, W, 3] uint8
         │
         ▼
   ┌─────────────────────────────┐
   │  Grounded Observation (PNG)  │
   └──────────┬──────────────────┘
              │
              ▼
   ┌─────────────────────────────┐
   │  Pi-0 + LoRA (3.3B params)  │  ← Fine-tune with flow matching loss
   │  Vision-Language-Action      │     Only ~0.2–0.5% params trainable
   └─────────────────────────────┘
```

GPU memory is managed by loading/unloading models sequentially (~24 GB peak) or keeping all loaded (~40 GB).

## Observation Modes

The pipeline supports two observation modes, configurable via `observation_mode` in `config/pipeline.yaml` or `--observation_mode` on the CLI:

### `depth_only` (default)

The grounded observation is a single colorized masked depth image. All RGB information is discarded — the model sees only depth structure of task-relevant objects.

```
┌────────────────────────┐
│                        │
│   Colorized Masked     │
│   Depth (turbo)        │
│   [H, W, 3]            │
│                        │
└────────────────────────┘
```

### `hybrid`

A side-by-side composite with grounded depth on the left and original RGB on the right. Both halves are resized to fit the same `[H, W, 3]` output dimensions, so nothing downstream changes.

```
┌────────────┬───────────┐
│            │           │
│  Colorized │  Original │
│  Masked    │  RGB      │
│  Depth     │  Image    │
│  [H, W//2] │  [H, W//2]│
│            │           │
└────────────┴───────────┘
         [H, W, 3]
```

This preserves texture and appearance cues (e.g., distinguishing a crinkly bag from a smooth apple) while still providing grounded depth for spatial reasoning.

## Segmentation Modes

The pipeline supports two segmentation modes, configurable via `segmentation_mode` in `config/pipeline.yaml` or `--segmentation_mode` on the CLI:

### `per_frame` (default)

Runs Qwen3-VL + SAM3 independently on every frame. Most accurate but slowest (~10s/frame).

### `tracking`

Runs Qwen3-VL on keyframes only, then uses SAM3 Video to stream masks across all frames. ~3-5x faster for preprocessing.

| | Per-Frame | Tracking (keyframe_interval=30) |
|---|---|---|
| Qwen calls/camera | Every frame | ~1/30 frames (keyframes only) |
| SAM cost/frame | ~2-3s (full encode+decode) | ~0.1-0.3s (streaming decoder) |
| Depth Pro | ~3s/frame | ~3s/frame (unchanged) |
| **Estimated total (7402 frames)** | ~62 hours | ~8-12 hours |

SAM3 Video uses text-prompted tracking — object names from Qwen keyframes are passed as text prompts, allowing SAM3 to detect objects as they enter the frame (important for wrist cameras).

### Camera Types

Cameras can be classified as `static` (fixed viewpoint) or `wrist` (moving with the robot arm). Wrist cameras benefit from more frequent re-detection since objects enter/exit the frame:

```yaml
tracking:
  keyframe_interval: 30          # Static cameras: every 30 frames
  wrist_keyframe_interval: 15    # Wrist cameras: every 15 frames
  camera_types:
    cam_0: "static"
    cam_4: "wrist"
```

## Project Structure

```
grounded_vla_training/
├── config/
│   ├── pipeline.yaml            # Perception pipeline config
│   └── training.yaml            # VLA training config
├── perception/
│   ├── qwen_grounder.py         # Qwen3-VL object detection + localization
│   ├── sam_segmenter.py         # SAM3 per-frame instance segmentation
│   ├── sam_tracker.py           # SAM3 Video streaming tracker
│   ├── depth_estimator.py       # Depth Pro metric depth
│   ├── grounding_pipeline.py    # Orchestrates all models (per_frame & tracking)
│   └── visualize.py             # Visualization utilities
├── training/
│   ├── train.py                 # Main training loop (DDP, W&B, checkpointing)
│   ├── dataset.py               # PyTorch dataset for grounded observations
│   └── model.py                 # Pi-0 + LoRA wrapper, flow matching loss
├── scripts/
│   ├── explore_dataset.py       # Analyze a LeRobot dataset
│   ├── test_perception.py       # Test pipeline on sample frames
│   └── preprocess_dataset.py    # Run pipeline on entire dataset
├── utils/
│   └── device.py                # Centralized device selection (cuda/mps/cpu)
├── data/                        # Local data (gitignored)
└── outputs/                     # Results and visualizations
```

## Quick Start

### 1. Environment Setup

Create a conda environment with all dependencies:

```bash
conda create -n env1 python=3.11
conda activate env1

pip install torch torchvision torchaudio
pip install transformers accelerate peft
pip install lerobot
pip install wandb matplotlib tqdm pyyaml
pip install pyav pillow numpy scipy pandas pyarrow
```

All commands below assume the environment is activated, or use:

```bash
conda run -n env1 <command>
```

### 2. Explore Your Dataset

Understand the structure and statistics of a LeRobot dataset before processing:

```bash
python -m scripts.explore_dataset \
    --dataset_dir /path/to/lerobot/dataset
```

Outputs a detailed report with frame counts, action/state dimensions and ranges, sample frames, and timeseries plots.

### 3. Test the Perception Pipeline

Verify the pipeline works on a few sample frames before committing to full preprocessing:

```bash
python -m scripts.test_perception \
    --dataset_dir /path/to/dataset \
    --stage full \
    --num_frames 3
```

Stages can be run individually: `qwen`, `sam`, `depth`, `full`, or `tracking`. Outputs timestamped visualization panels to `outputs/`.

To test with hybrid observations (side-by-side depth + RGB):

```bash
python -m scripts.test_perception \
    --dataset_dir /path/to/dataset \
    --stage full \
    --observation_mode hybrid
```

To test SAM3 Video tracking on one episode:

```bash
python -m scripts.test_perception \
    --dataset_dir /path/to/dataset \
    --stage tracking \
    --episode 0 \
    --max_frames 30

# With Qwen 2B (faster grounding):
python -m scripts.test_perception \
    --dataset_dir /path/to/dataset \
    --stage tracking \
    --model_id Qwen/Qwen3-VL-2B-Instruct \
    --max_frames 30
```

### 4. Preprocess the Full Dataset

Run the grounding pipeline on every frame to produce training-ready observations:

```bash
python -m scripts.preprocess_dataset \
    --dataset_dir /path/to/dataset \
    --output_dir /path/to/preprocessed \
    --config config/pipeline.yaml
```

To preprocess with hybrid observations, pass `--observation_mode hybrid` (or set it in `config/pipeline.yaml`):

```bash
python -m scripts.preprocess_dataset \
    --dataset_dir /path/to/dataset \
    --output_dir /path/to/preprocessed_hybrid \
    --observation_mode hybrid
```

To preprocess with tracking mode (faster) and/or Qwen 2B:

```bash
python -m scripts.preprocess_dataset \
    --dataset_dir /path/to/dataset \
    --output_dir /path/to/preprocessed \
    --segmentation_mode tracking

# With Qwen 2B for even faster preprocessing:
python -m scripts.preprocess_dataset \
    --dataset_dir /path/to/dataset \
    --output_dir /path/to/preprocessed \
    --segmentation_mode tracking \
    --model_id Qwen/Qwen3-VL-2B-Instruct
```

This is **resumable** — if interrupted, re-run the same command and it skips already-processed frames.

Output structure:

```
preprocessed/
├── grounded/          # [H, W, 3] uint8 colorized masked depth PNGs
├── depth_raw/         # [H, W] float32 raw masked depth .npy files
├── meta/              # Per-frame JSON metadata (objects, timings, etc.)
└── preprocessing_summary.json
```

### 5. Train the VLA Model

```bash
python -m training.train \
    --config config/training.yaml \
    --dataset_dir /path/to/original/dataset \
    --preprocessed_dir /path/to/preprocessed
```

For multi-GPU distributed training:

```bash
torchrun --nproc_per_node 2 -m training.train \
    --config config/training.yaml \
    --dataset_dir /path/to/dataset \
    --preprocessed_dir /path/to/preprocessed
```

Training logs (loss, LR, gradient norm, sample images) are sent to [Weights & Biases](https://wandb.ai). Checkpoints are saved to `checkpoints/` every 5000 steps by default.

## Configuration

### `config/pipeline.yaml` — Perception

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `qwen_grounder` | `model_id` | `Qwen/Qwen3-VL-8B-Instruct` | Vision-language model (`2B` or `8B`) |
| | `max_pixels` | 589824 (768²) | Max input resolution |
| `sam_segmenter` | `model_id` | `facebook/sam3` | Segmentation model |
| | `threshold` | 0.5 | IoU threshold |
| `depth_estimator` | `model_id` | `apple/DepthPro-hf` | Depth model |
| `pipeline` | `observation_mode` | `depth_only` | `depth_only` or `hybrid` (side-by-side depth+RGB) |
| | `segmentation_mode` | `per_frame` | `per_frame` or `tracking` (SAM3 Video) |
| | `depth_colormap` | `turbo` | Matplotlib colormap |
| | `output_height/width` | 480 / 640 | Output resolution |
| `tracking` | `keyframe_interval` | 30 | Re-run Qwen every N frames |
| | `score_threshold` | 0.3 | Min tracking confidence |
| | `camera_types` | (none) | Per-camera: `"static"` or `"wrist"` |
| | `wrist_keyframe_interval` | 15 | Override interval for wrist cameras |
| | `reset_on_object_change` | true | Reset session on re-detected object change |

### `config/training.yaml` — Training

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `model` | `checkpoint` | `physical-intelligence/pi0` | Base VLA model |
| | `lora_rank` | 16 | LoRA rank |
| | `lora_alpha` | 32 | LoRA scaling factor |
| `training` | `learning_rate` | 1e-5 | Peak LR |
| | `batch_size` | 128 | Global batch size |
| | `max_steps` | 50000 | Total training steps |
| | `warmup_steps` | 1000 | Linear warmup steps |
| | `mixed_precision` | `bf16` | AMP dtype |
| | `gradient_clip_max_norm` | 1.0 | Max gradient norm |
| `data` | `action_chunk_size` | 50 | Future action steps per sample |
| `logging` | `wandb_project` | `grounded-vla` | W&B project name |
| | `checkpoint_every` | 5000 | Steps between checkpoints |

## Dataset Format

This project works with datasets in [LeRobot v3.0 format](https://github.com/huggingface/lerobot):

```
dataset/
├── meta/
│   ├── info.json              # Metadata (fps, dimensions, features)
│   ├── stats.json             # Normalization statistics
│   ├── tasks.parquet          # Episode → task instruction mapping
│   └── episodes/
├── data/                      # Parquet files with actions/states
└── videos/                    # MP4 video per camera per chunk
    ├── observation.images.cam_0/
    ├── observation.images.cam_2/
    └── observation.images.cam_4/
```

**Example dataset** (`pick_place_v1`):
- 19 episodes, 7402 frames across 3 cameras (640×480 RGB, 30 fps)
- 16-DOF bimanual robot (openarm)
- Task: "Pick up soda can and place it in the box"

## Perception Modules

### Qwen3-VL Grounder

Detects task-relevant objects and classifies them by role:

| Role | Description | Example |
|------|-------------|---------|
| **Effector** | Robot arm or gripper | "left gripper", "right gripper" |
| **Target** | Object being manipulated | "soda can", "cup" |
| **Receptacle** | Destination for the target | "box", "bin", "tray" |

Bounding boxes are output in Qwen's 0–1000 normalized coordinate system and converted to pixel coordinates. The model is prompted with the task instruction for context-aware detection.

### SAM3 Segmenter (per_frame mode)

Converts bounding boxes into precise instance segmentation masks. Vision embeddings are computed once and reused across all objects for efficiency.

**Important**: SAM3 is text-conditioned via a CLIP text encoder. Each object must be accompanied by a text prompt (e.g., `"segment the soda can"`), otherwise the model errors with *"You must specify exactly one of input_ids or text_embeds"*.

### SAM3 Video Tracker (tracking mode)

Streams text-prompted segmentation masks across video frames using `Sam3VideoModel`. Objects are specified by name (from Qwen keyframes) and tracked frame-by-frame with a streaming decoder (~10x faster than per-frame SAM3).

The tracker automatically resets sessions when re-detected objects change at keyframe boundaries — e.g., if the robot picks up a new object mid-episode.

### Depth Pro Estimator

Estimates metric depth (in meters) from a single RGB image. Outputs a `[H, W]` float32 array. Non-finite values are automatically clipped and negative depths are clamped to zero.

### Pipeline Orchestration

`GroundingPipeline` chains all three models and manages GPU memory:

- **Sequential mode** (default): Load → process → unload each model in turn. Peak ~24 GB.
- **Persistent mode** (`keep_all_loaded=True`): All models stay on GPU. Faster for batch processing but needs ~40 GB.

Three processing APIs are available:
- `process(image, instruction)` — single frame (per_frame mode)
- `process_batch(images, instruction)` — multiple independent frames (per_frame mode)
- `process_episode(frames, instruction, keyframe_interval)` — video tracking mode with Qwen keyframes + SAM3 Video streaming

## Training Details

### Model

The base model is [Pi-0](https://www.physicalintelligence.company/blog/pi0) (~3.3B parameters):
- PaliGemma VLM backbone (SigLIP vision encoder + Gemma 2B language model)
- Separate Gemma action expert (~300M params)
- Flow matching for action generation

LoRA adapters are applied to all linear layers, making only ~0.2–0.5% of parameters trainable. Base weights stay frozen.

### Flow Matching Loss

Pi-0 uses rectified flow for action generation:

```
t ~ Uniform(0, 1)
ε ~ Normal(0, I)
x_t = (1 - t) · ε + t · target_action        # interpolation
v_target = target_action - ε                    # true velocity
loss = MSE(model(x_t, t, obs, instr), v_target) # velocity prediction
```

### Training Features

- **Mixed precision**: bfloat16 via `torch.amp.autocast`
- **Multi-GPU**: DistributedDataParallel with NCCL backend
- **LR schedule**: Cosine annealing with linear warmup
- **Gradient accumulation**: Configurable accumulation steps
- **NaN handling**: Skips batches with NaN/inf loss and logs count to W&B
- **Checkpointing**: Saves LoRA weights + optimizer/scheduler state

### Training Data Format

Each training sample contains:

| Field | Shape | Description |
|-------|-------|-------------|
| `observation` | `[3, H, W]` | Grounded depth image (float, 0–1) |
| `action_chunk` | `[50, 16]` | Future action sequence |
| `action_mask` | `[50]` | Valid timestep mask (bool) |
| `state` | `[16]` | Current proprioceptive state |
| `instruction` | `str` | Task description |

## Device Support

The project auto-detects the best available accelerator:

1. **CUDA** (NVIDIA GPUs) — preferred
2. **MPS** (Apple Silicon) — fallback
3. **CPU** — last resort

All modules default to auto-detection. You can override by passing `device="cuda:1"` (or similar) to any constructor.

## Troubleshooting

**SAM3 "must specify input_ids or text_embeds"**: SAM3 requires text input alongside box prompts. This is handled automatically — if you see this error, ensure you're using the latest version of `perception/sam_segmenter.py`.

**OOM during preprocessing**: The sequential loading mode (default) needs ~24 GB. If that's too much, process fewer cameras or reduce `max_pixels` in `config/pipeline.yaml`.

**Preprocessing interrupted**: Re-run the same `preprocess_dataset` command. It skips frames that already have output files.

**W&B not configured**: Run `wandb login` before training, or set `WANDB_API_KEY` in your environment.
