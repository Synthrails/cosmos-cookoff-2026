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
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  SAM3             │  → Precise instance segmentation from boxes
│  Segmenter        │     Output: per-object binary masks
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

## Project Structure

```
grounded_vla_training/
├── config/
│   ├── pipeline.yaml            # Perception pipeline config
│   └── training.yaml            # VLA training config
├── perception/
│   ├── qwen_grounder.py         # Qwen3-VL object detection + localization
│   ├── sam_segmenter.py         # SAM3 instance segmentation
│   ├── depth_estimator.py       # Depth Pro metric depth
│   ├── grounding_pipeline.py    # Orchestrates all three models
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

Stages can be run individually: `qwen`, `sam`, `depth`, or `full`. Outputs timestamped visualization panels to `outputs/`.

### 4. Preprocess the Full Dataset

Run the grounding pipeline on every frame to produce training-ready observations:

```bash
python -m scripts.preprocess_dataset \
    --dataset_dir /path/to/dataset \
    --output_dir /path/to/preprocessed \
    --config config/pipeline.yaml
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
| `qwen_grounder` | `model_id` | `Qwen/Qwen3-VL-8B-Instruct` | Vision-language model |
| | `max_pixels` | 589824 (768²) | Max input resolution |
| `sam_segmenter` | `model_id` | `facebook/sam3` | Segmentation model |
| | `threshold` | 0.5 | IoU threshold |
| `depth_estimator` | `model_id` | `apple/DepthPro-hf` | Depth model |
| `pipeline` | `depth_colormap` | `turbo` | Matplotlib colormap |
| | `output_height/width` | 480 / 640 | Output resolution |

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

### SAM3 Segmenter

Converts bounding boxes into precise instance segmentation masks. Vision embeddings are computed once and reused across all objects for efficiency.

**Important**: SAM3 is text-conditioned via a CLIP text encoder. Each object must be accompanied by a text prompt (e.g., `"segment the soda can"`), otherwise the model errors with *"You must specify exactly one of input_ids or text_embeds"*.

### Depth Pro Estimator

Estimates metric depth (in meters) from a single RGB image. Outputs a `[H, W]` float32 array. Non-finite values are automatically clipped and negative depths are clamped to zero.

### Pipeline Orchestration

`GroundingPipeline` chains all three models and manages GPU memory:

- **Sequential mode** (default): Load → process → unload each model in turn. Peak ~24 GB.
- **Persistent mode** (`keep_all_loaded=True`): All models stay on GPU. Faster for batch processing but needs ~40 GB.

Both `process(image, instruction)` and `process_batch(images, instruction)` APIs are available. Batch mode is more efficient as each model processes all images before unloading.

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
