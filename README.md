# Grounded Perception for Robust Robot Learning

> **NVIDIA Cosmos Cookoff 2026 Submission**

| | |
|---|---|
| **Model** | NVIDIA Cosmos Reason 2 (8B VLM with chain-of-thought spatial reasoning) |
| **Application** | Warehouse pick-and-place robotics |
| **What it does** | Visual grounding for robust VLA training — less data, better generalization |
| **Key insight** | Replace raw RGB observations with grounded masked depth, making policies invariant to lighting, appearance, and background changes |

---

## Demo

<!-- TODO: Replace with actual demo video/GIF -->
*[Demo video: pipeline running on warehouse pick-and-place task, showing grounded observations and robot execution]*

---

## Why Grounding Matters

Standard Vision-Language-Action (VLA) policies trained on raw RGB images learn to associate **pixel appearance** with actions. This makes them brittle:

- **Lighting changes** (day vs. night, shadows, overhead vs. natural light) shift pixel distributions
- **Background clutter** (different tables, walls, objects nearby) confuses learned features
- **Texture/color variation** (same object in different colors, reflective surfaces) breaks recognition

**Grounded depth** solves this by keeping only what matters: the **spatial structure** of task-relevant objects. The pipeline:

1. Identifies task-relevant objects by semantic role (gripper, target object, destination)
2. Segments them precisely from the background
3. Estimates depth and masks out everything irrelevant
4. Produces a colorized depth image showing only spatial relationships

The result: policies that generalize across environments with **less training data**, because they learn spatial manipulation skills rather than appearance matching.

---

## Architecture

```
RGB Frame + Task Instruction ("pick up the apple and place it in the tray")
        |
        v
+----------------------------------+
|  Cosmos Reason 2 (8B)            |  Chain-of-thought reasoning to detect
|  Visual Grounder                 |  task-relevant objects with semantic roles
|  (nvidia/Cosmos-Reason2-8B)      |  Output: bounding boxes + roles
+----------------+-----------------+  (Effector / Target / Receptacle)
                 |
        [Keyframes only]
                 |
                 v
+----------------------------------+
|  SAM3 PCS                        |  Box-prompted instance segmentation
|  Keyframe Segmenter              |  Precise pixel-level masks from boxes
|  (facebook/sam3)                 |  Runs on keyframes (~every 30 frames)
+----------------+-----------------+
                 |
                 v
+----------------------------------+
|  SAM3 Video Tracker              |  Propagates masks across frames using
|  Mask Propagation                |  motion + appearance cues
|  (facebook/sam3)                 |  ~0.1-0.3s/frame (vs ~7s for per-frame)
+----------------+-----------------+
                 |
                 v
+----------------------------------+
|  Depth Anything 3                |  Monocular depth on full unmasked frame
|  (depth-anything/DA3-BASE)       |  Then mask out background (depth=0)
+----------------+-----------------+
                 |
                 v
   Colorize masked depth (turbo colormap)
                 |
                 v
+----------------------------------+
|  Grounded Observation (PNG)      |  Only task-relevant spatial structure
|  [480 x 640 x 3] uint8          |  Fed to policy for training/inference
+----------------------------------+
                 |
                 v
+----------------------------------+
|  Pi-0 + LoRA (~3.3B params)     |  Fine-tuned with flow matching loss
|  Vision-Language-Action Policy   |  Only ~0.27% params trainable (~9M)
+----------------------------------+
```

### How Tracking Works

Rather than running the full detection + segmentation pipeline on every frame (slow, ~7s/frame), we use a **track-then-detect** approach:

1. **Keyframes** (every ~30 frames): Run Cosmos Reason 2 to detect objects, then SAM3 PCS to segment them
2. **Intermediate frames**: SAM3 Video Tracker propagates masks temporally using motion and appearance cues
3. **Adaptive re-detection**: If tracked objects are lost (confidence drops), trigger early re-detection

This achieves **3-5x speedup** with minimal quality loss, making it practical to process large datasets.

---

## Setup & Deployment

### Prerequisites

- **GPU**: NVIDIA GPU with 12GB+ VRAM (24GB+ recommended for `--keep_all_loaded`)
- **Python**: 3.11
- **CUDA**: 12.4+

### Environment Setup

**Preprocessing environment** (grounding pipeline):

```bash
conda create -n grounding python=3.11
conda activate grounding

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers accelerate
pip install pyav pillow numpy scipy pandas pyarrow pyyaml tqdm

# Depth Anything 3
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
cd Depth-Anything-3 && pip install -e . && cd ..
```

**Training environment** (requires different `transformers` version):

```bash
conda create -n training python=3.11
conda activate training

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi" \
    --force-reinstall --no-deps
pip install "tokenizers>=0.21,<0.22" "peft>=0.17.0"
pip install "lerobot @ git+https://github.com/huggingface/lerobot.git"
pip install wandb scipy
```

### End-to-End Workflow

#### Step 1: Preprocess Dataset (Grounding Pipeline)

Run the perception pipeline on your recorded LeRobot dataset to produce grounded observations:

```bash
conda activate grounding

python -m scripts.preprocess_dataset \
    --dataset_dir /path/to/lerobot/dataset \
    --output_dir /path/to/output \
    --config config/pipeline.yaml \
    --segmentation_mode tracking \
    --keep_all_loaded
```

| Flag | Description |
|------|-------------|
| `--dataset_dir` | Path to your LeRobot v3.0 dataset |
| `--output_dir` | Where to save grounded PNGs, raw depth, and metadata |
| `--config` | Path to `config/pipeline.yaml` |
| `--segmentation_mode` | `tracking` (recommended, 3-5x faster) or `per_frame` |
| `--keep_all_loaded` | Keep all models on GPU simultaneously (~40GB VRAM, faster) |
| `--camera` | Process one camera only (e.g. `observation.images.cam_0`) |
| `--model_id` | Override grounder model (e.g. `Qwen/Qwen3-VL-2B-Instruct` for speed) |

Output:
```
output/
├── grounded/          # Colorized masked depth PNGs
├── depth_raw/         # Raw masked depth .npy files
├── meta/              # Per-frame metadata JSONs
└── preprocessing_summary.json
```

The pipeline is **resumable** — re-run the same command to pick up where you left off.

#### Step 2: Create Grounded LeRobot Dataset

Combine the grounded PNGs with original state/action data:

```bash
conda activate training

python -m scripts.create_grounded_lerobot_dataset \
    --dataset_dir /path/to/original/dataset \
    --grounded_dir /path/to/preprocessed/output \
    --output_dir /path/to/output \
    --repo_id my-grounded-dataset \
    --cameras cam_0 cam_2 \
    --joint_range 8 16
```

#### Step 3: Train Pi-0 with LoRA

```bash
conda activate training

python -m lerobot.scripts.lerobot_train \
    --policy.type=pi0 \
    --policy.pretrained_path=lerobot/pi0_base \
    --policy.push_to_hub=false \
    --dataset.repo_id=my-grounded-dataset \
    --dataset.root=/path/to/my-grounded-dataset \
    --output_dir=./outputs/train_pi0 \
    --batch_size=32 \
    --steps=10000 \
    --save_freq=2000 \
    --log_freq=100 \
    --wandb.enable=true \
    --peft.method_type=LORA \
    --peft.target_modules='["q_proj","k_proj","v_proj","o_proj"]'
```

Or use the training script with YAML config:

```bash
bash scripts/train_grounded.sh pi0 \
    --dataset_dir /path/to/dataset \
    --preprocessed_dir /path/to/preprocessed
```

For cloud training, use `scripts/setup_cloud.sh` to bootstrap a GPU VM with all dependencies.

---

## Configuration

### `config/pipeline.yaml` — Perception Pipeline

```yaml
cosmos_grounder:
  model_id: "nvidia/Cosmos-Reason2-8B"    # Chain-of-thought spatial reasoning
  max_new_tokens: 4096

sam_segmenter:
  model_id: "facebook/sam3"               # Box-prompted segmentation

depth_estimator:
  model_id: "depth-anything/DA3-BASE"     # 120M params, ~23ms/frame

pipeline:
  grounder_type: "cosmos"                 # "cosmos" or "qwen"
  observation_mode: "depth_only"          # "depth_only" or "hybrid"
  segmentation_mode: "tracking"           # "tracking" or "per_frame"

tracking:
  role_search_interval: 30                # Re-detect every N frames
  score_threshold: 0.3                    # Tracking confidence threshold
```

### `config/training_pi0.yaml` — Training

```yaml
model:
  policy_type: "pi0"
  checkpoint: "lerobot/pi0_base"
  lora_rank: 16
  lora_alpha: 32

training:
  learning_rate: 1.0e-5
  batch_size: 128
  max_steps: 50000
  warmup_steps: 1000
  mixed_precision: "bf16"
```

---

## Results

| Metric | Value |
|--------|-------|
| Pi-0 flow matching loss (10K steps) | ~0.12 |
| Preprocessing speed (tracking mode) | ~0.15-0.5s/frame |
| Trainable parameters | ~9M / 3.3B (~0.27%) |

---

## Project Structure

```
.
├── config/
│   ├── pipeline.yaml                   # Perception pipeline config
│   ├── training.yaml                   # Base training config
│   └── training_pi0.yaml              # Pi-0 LoRA training config
├── perception/
│   ├── grounding_pipeline.py           # Orchestrates all models (per_frame & tracking)
│   ├── cosmos_grounder.py              # Cosmos Reason 2 visual grounder
│   ├── qwen_grounder.py               # Qwen3-VL visual grounder (alternative)
│   ├── grounder_factory.py             # Factory for swappable grounders
│   ├── grounding_prompt.py             # Shared grounding prompt template
│   ├── sam_segmenter.py                # SAM3 PCS keyframe segmentation
│   ├── sam_tracker.py                  # SAM3 Video mask propagation
│   ├── depth_estimator.py              # Depth Anything 3 monocular depth
│   └── visualize.py                    # Visualization utilities
├── training/
│   ├── train.py                        # Training loop (DDP, W&B, checkpointing)
│   ├── dataset.py                      # PyTorch dataset for grounded observations
│   └── model.py                        # Pi-0 + LoRA wrapper, flow matching loss
├── scripts/
│   ├── preprocess_dataset.py           # Run grounding pipeline on entire dataset
│   ├── create_grounded_lerobot_dataset.py  # Build grounded LeRobot dataset
│   ├── test_perception.py              # Test pipeline on sample frames
│   ├── make_episode_video.py           # Render video from grounded frames
│   ├── train_grounded.sh              # Local training with YAML config
│   ├── train_pi0.sh                   # Direct Pi-0 LoRA training
│   └── setup_cloud.sh                # Cloud GPU VM setup
├── utils/
│   └── device.py                       # Centralized device selection (CUDA/MPS/CPU)
└── README.md
```

---

## Utilities

**Render a video from grounded frames:**
```bash
python -m scripts.make_episode_video \
    --grounded_dir /path/to/grounded \
    --output video.mp4 \
    --start_frame 0 --end_frame 953 \
    --cameras cam_0 --fps 30
```

**Test the perception pipeline on sample frames:**
```bash
python -m scripts.test_perception \
    --dataset_dir /path/to/dataset \
    --stage full \
    --num_frames 3
```
