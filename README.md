# FactoryLens: Grounded Warehouse Manipulation

> **NVIDIA Cosmos Cookoff 2026 Submission**

## Overview

<table style="width: 100%; border-collapse: collapse; font-family: sans-serif; color: #333;">
  <thead>
    <tr style="background-color: #d3d3d3; color: #000000; text-align: left;">
      <th style="padding: 12px; border: 1px solid #ccc; font-weight: bold;">Model</th>
      <th style="padding: 12px; border: 1px solid #ccc; font-weight: bold;">Workload</th>
      <th style="padding: 12px; border: 1px solid #ccc; font-weight: bold;">Use Case</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="padding: 12px; border: 1px solid #ccc;">
        <a href="https://huggingface.co/nvidia/Cosmos-Reason2-8B" style="color: #0066cc;">Cosmos Reason 2 8B</a>
      </td>
      <td style="padding: 12px; border: 1px solid #ccc;">Inference</td>
      <td style="padding: 12px; border: 1px solid #ccc;">Grounded perception for warehouse pick-and-place robotics</td>
    </tr>
  </tbody>
</table>

Robot policies trained on raw RGB overfit to visual appearance: small shifts in lighting, backgrounds, and textures can cause erratic and even violent robot behaviors that cause damage to warehouse goods. Fixing this typically requires massive datasets to capture visual variability. This pipeline uses Cosmos Reason 2's spatial reasoning to identify task-relevant objects, then replaces RGB observations with grounded masked depth that captures only spatial structure. The result is smoother policies that generalize across environments with less training data.

---

## Demo

<iframe width="560" height="315" src="https://www.youtube.com/embed/2whA6Fc7EL8?si=9ITjBkjaDAVd1htu" title="YouTube video player" frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>

---

## Evaluation Guide

<table style="width: 100%; border-collapse: collapse; font-family: sans-serif; color: #333;">
  <thead>
    <tr>
      <th colspan="2" style="padding: 14px; border: 1px solid #ccc; background-color: #76b900; color: #000000; text-align: left; font-size: 1.05em;">Quality of Ideas — Application of Cosmos Reason</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f9f9f9; color: #000;">
      <td style="padding: 10px 14px; border: 1px solid #ccc; width: 30%; font-weight: bold;">Spatial reasoning backbone</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Cosmos Reason 2 uses chain-of-thought reasoning to identify objects by semantic role (effector, target, receptacle) (<a href="#architecture" style="color: #0066cc;">Architecture</a>)</td>
    </tr>
    <tr>
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Industrial application</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Warehouse pick-and-place robotics, validated on physical hardware (<a href="https://openarm.dev/" style="color: #0066cc;">OpenArm</a> robot)</td>
    </tr>
    <tr style="background-color: #f9f9f9; color: #000;">
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Grounded perception</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Replaces brittle RGB with masked depth that captures only spatial structure (<a href="#challenges-why-grounding-matters" style="color: #0066cc;">Challenges</a>)</td>
    </tr>
  </tbody>
</table>

<br/>

<table style="width: 100%; border-collapse: collapse; font-family: sans-serif; color: #333;">
  <thead>
    <tr>
      <th colspan="2" style="padding: 14px; border: 1px solid #ccc; background-color: #76b900; color: #000000; text-align: left; font-size: 1.05em;">Technical Implementation — Reproducibility &amp; Quality</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f9f9f9; color: #000;">
      <td style="padding: 10px 14px; border: 1px solid #ccc; width: 30%; font-weight: bold;">Reproducible workflow</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Step-by-step cross-linked sections: <a href="#environment-setup" style="color: #0066cc;">Setup</a> &#8594; <a href="#step-1-preprocess-dataset-grounding-pipeline" style="color: #0066cc;">Preprocess</a> &#8594; <a href="#step-3-train-pi-0-with-lora" style="color: #0066cc;">Train</a> &#8594; <a href="#pre-trained-checkpoint" style="color: #0066cc;">Inference</a></td>
    </tr>
    <tr>
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Toy dataset included</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">BridgeData V2 subset (~240 episodes, ~100 MB) with one-command download (<a href="#try-it-yourself-bridgedata-v2" style="color: #0066cc;">Try It Yourself</a>)</td>
    </tr>
    <tr style="background-color: #f9f9f9; color: #000;">
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Documentation</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Clear input/output docs with flag tables at each pipeline stage</td>
    </tr>
    <tr>
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Benchmarks</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Flow matching loss, preprocessing speed, parameter efficiency (<a href="#results" style="color: #0066cc;">Results</a>)</td>
    </tr>
    <tr style="background-color: #f9f9f9; color: #000;">
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Pre-trained checkpoint</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Immediate inference without training (<a href="#pre-trained-checkpoint" style="color: #0066cc;">Pre-trained Checkpoint</a>)</td>
    </tr>
  </tbody>
</table>

<br/>

<table style="width: 100%; border-collapse: collapse; font-family: sans-serif; color: #333;">
  <thead>
    <tr>
      <th colspan="2" style="padding: 14px; border: 1px solid #ccc; background-color: #76b900; color: #000000; text-align: left; font-size: 1.05em;">Design — User Experience</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f9f9f9; color: #000;">
      <td style="padding: 10px 14px; border: 1px solid #ccc; width: 30%; font-weight: bold;">Cross-linked navigation</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Setup, troubleshooting, and try-it-yourself sections reference each other</td>
    </tr>
    <tr>
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Troubleshooting</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Comprehensive guides for macOS, LeRobot, and cloud training issues (<a href="#troubleshooting" style="color: #0066cc;">Troubleshooting</a>)</td>
    </tr>
    <tr style="background-color: #f9f9f9; color: #000;">
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Utility scripts</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Video reconstruction, grounding visualization, stats recomputation (<a href="#utilities" style="color: #0066cc;">Utilities</a>)</td>
    </tr>
    <tr>
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Dual platform support</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">NVIDIA GPU (CUDA) and macOS (MPS) (<a href="#system-requirements" style="color: #0066cc;">System Requirements</a>)</td>
    </tr>
    <tr style="background-color: #f9f9f9; color: #000;">
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Dataset compatibility</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">LeRobot v2.0 and v3.0 format support</td>
    </tr>
  </tbody>
</table>

<br/>

<table style="width: 100%; border-collapse: collapse; font-family: sans-serif; color: #333;">
  <thead>
    <tr>
      <th colspan="2" style="padding: 14px; border: 1px solid #ccc; background-color: #76b900; color: #000000; text-align: left; font-size: 1.05em;">Impact — Problem &amp; Vision</th>
    </tr>
  </thead>
  <tbody>
    <tr style="background-color: #f9f9f9; color: #000;">
      <td style="padding: 10px 14px; border: 1px solid #ccc; width: 30%; font-weight: bold;">Solves brittleness</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">RGB-trained robot policies fail under lighting, background, and texture variation</td>
    </tr>
    <tr>
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Less training data</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Grounded depth representations generalize across environments</td>
    </tr>
    <tr style="background-color: #f9f9f9; color: #000;">
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Warehouse automation</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Addresses labor shortages in logistics and manufacturing</td>
    </tr>
    <tr>
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Safer collaboration</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Spatial understanding over pixel matching enables predictable human-robot behavior</td>
    </tr>
    <tr style="background-color: #f9f9f9; color: #000;">
      <td style="padding: 10px 14px; border: 1px solid #ccc; font-weight: bold;">Fully open-source</td>
      <td style="padding: 10px 14px; border: 1px solid #ccc;">Pipeline and hardware (<a href="https://openarm.dev/" style="color: #0066cc;">OpenArm</a>) for community adoption</td>
    </tr>
  </tbody>
</table>

---

## Challenges: Why Grounding Matters

Standard Vision-Language-Action (VLA) policies trained on raw RGB images learn to associate **pixel appearance** with actions. This makes them brittle:

- **Lighting changes** (day vs. night, shadows, overhead vs. natural light) shift pixel distributions
- **Background clutter** (different tables, walls, objects nearby) confuses learned features
- **Texture/color/orientation variation** (same object in different colors, rotated, or viewed from a new angle) breaks recognition

**Grounded depth** solves this by keeping only what matters: the **spatial structure** of task-relevant objects. The pipeline:

1. **Identifies task-relevant objects** by semantic role (gripper, target object, destination)
2. **Segments** them precisely from the background
3. **Estimates depth and masks** out everything irrelevant
4. **Produces a colorized depth image** showing only spatial relationships

The result: policies are **smoother** and generalize across environments with **less training data**, because they learn spatial manipulation skills rather than appearance matching.

---

## Data Curation

> **Note:** Our training dataset is not publicly released. The pipeline works with any LeRobot v3.0 dataset — see [Try It Yourself: BridgeData V2](#try-it-yourself-bridgedata-v2) for a walkthrough using a public dataset.

### Source Dataset

The training data comes from a bimanual robot operating in a warehouse setting. Episodes are recorded via teleoperation in [LeRobot v3.0](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) format, capturing multi-camera video (overhead, left wrist, right wrist) and joint states at 30 fps. Although the robot has 16-DOF (both arms), only the right arm (8-DOF) is used for pick-and-place — the dataset is cleaned to keep only right-arm joints.

### Curation Pipeline

Raw teleoperation recordings are transformed into grounded training data through a 5-step pipeline:

1. **Frame Extraction** — Video frames are decoded from per-camera MP4 files using episode boundary metadata to correctly index multi-episode recordings.

2. **Object Grounding** — Cosmos Reason 2 receives each frame alongside the task instruction (e.g. *"Pick up the fruit and place it in the bin*) and uses chain-of-thought reasoning to identify task-relevant objects. Each object is classified by role — **Effector** (gripper), **Target** (object to manipulate), or **Receptacle** (destination) — and localized with a bounding box.

3. **Segmentation & Tracking** — On keyframes, SAM3 PCS converts bounding boxes into precise pixel-level masks. Between keyframes, SAM3 Video Tracker propagates masks temporally using motion and appearance cues. If tracked objects are lost, re-detection is triggered adaptively.

4. **Depth Estimation & Masking** — Depth Anything 3 estimates monocular depth on the full unmasked frame (preserving scene-level spatial context), then segmentation masks are applied to zero out background regions.

5. **Colorization & Output** — Masked depth maps are colorized (turbo colormap: blue = near, red = far) and saved as the final grounded observation PNGs alongside raw depth arrays and per-frame metadata.

### Output Format

Each processed dataset produces:

```
output/
├── grounded/          # Colorized masked depth PNGs [480x640x3 uint8]
├── depth_raw/         # Raw masked depth arrays [480x640 float32 .npy]
├── meta/              # Per-frame JSON (success, detected objects, timings)
└── preprocessing_summary.json
```

The grounded PNGs are then combined with the original state/action data to create a self-contained LeRobot dataset for policy training (see [Step 2](#step-2-create-grounded-lerobot-dataset)).

### Try It Yourself: BridgeData V2

We provide a download script that pulls a small subset (~240 episodes, ~100 MB) of [BridgeData V2](https://rail-berkeley.github.io/bridgedata/) from HuggingFace. (This allows you to avoid downloading the full 411 GB dataset). The subset includes 4 tabletop pick-and-place tasks across varied surface textures:

- `put_banana_in_colander` (dark wood table) — 44 episodes
- `put_spatula_on_cutting_board` (dark wood table) — 22 episodes
- `put_cucumber_in_cup` (light wood table) — 43 episodes
- `put_sushi_on_plate` (white table) — 131 episodes

These tasks demonstrate the kind of appearance variation that grounded depth handles well, where the robot uses the same manipulation skills across different backgrounds and objects.

> **Prerequisite:** Complete the [Environment Setup](#environment-setup) first to create the `grounding` and `training` conda environments.

**1. Download the subset** (uses [IPEC-COMMUNITY/bridge_orig_lerobot](https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot) on HuggingFace):

```bash
conda activate training
python scripts/download_bridge_subset.py --output_dir ./datasets/bridge_v2_subset
```

**2. Run the perception pipeline** on the downloaded subset:

```bash
conda activate grounding
python -m scripts.preprocess_dataset \
  --dataset_dir ./datasets/bridge_v2_subset \
  --output_dir ./outputs/bridge_v2_grounded \
  --config config/pipeline.yaml
```

**3. Create the grounded LeRobot dataset:**

```bash
conda activate training
python -m scripts.create_grounded_lerobot_dataset \
  --dataset_dir ./datasets/bridge_v2_subset \
  --grounded_dir ./outputs/bridge_v2_grounded \
  --output_dir ./datasets/local/bridge-v2-grounded \
  --repo_id local/bridge-v2-grounded \
  --cameras image_0 image_1 image_2 image_3 \
  --fps 5
```

> **Note:** The downloaded subset uses stats from the full BridgeData V2 dataset. If you plan to train a policy or deploy on a robot, recompute stats with: `python scripts/recompute_stats.py ./datasets/bridge_v2_subset`

---

## Architecture

```
RGB Frame + Task Instruction ("Pick up the apple and place it in the tray")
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
|  [480 x 640 x 3] uint8           |  Fed to policy for training/inference
+----------------------------------+
                 |
                 v
+----------------------------------+
|  Pi-0 + LoRA (~3.3B params)      |  Fine-tuned with flow matching loss
|  Vision-Language-Action Policy   |  Only ~0.27% params trainable (~9M)
+----------------------------------+
```

### How Tracking Works

Rather than running the full detection + segmentation pipeline on every frame (slow, ~7s/frame), we use a **track-then-detect** approach:

1. **First frame**: Run Cosmos Reason 2 to detect objects, then SAM3 PCS to segment them
2. **Subsequent frames**: SAM3 Video Tracker propagates masks temporally using motion and appearance cues
3. **Adaptive re-detection**: If tracked objects are lost (confidence drops), re-run detection every ~30 frames until objects are reacquired

This achieves **3-5x speedup** with minimal quality loss, making it practical to process large datasets.

---

## Setup & Deployment

### System Requirements

**Python**: 3.11 &nbsp;|&nbsp; **Conda** &nbsp;|&nbsp; **CUDA**: 12.4+ (recommended)

***Preprocessing Requirements (Grounding Pipeline)***

The pipeline loads 4 models (Cosmos Reason 2, SAM3 PCS, SAM3 Tracker, Depth Anything 3). They can run sequentially on less VRAM or co-resident for faster throughput.

| Configuration | GPU Memory | Speed |
|---|---|---|
| Sequential (default) | 12 GB | ~1-2s/frame |
| All models loaded (`--keep_all_loaded`) | 24 GB | ~0.15-0.5s/frame |
| Apple Silicon (MPS) | 36 GB unified | ~3-4s/frame |


***Training Requirements (Pi-0 + LoRA)***

Fine-tunes Pi-0 (~3.3B params) with LoRA (~9M trainable, ~0.27%). Only 1 GPU required.

| GPU | Dataset | Training Time |
|---|---|---|
| 1x H200 (141 GB) | 459 episodes | ~3 hours |
| 1x A100 (80 GB) | 459 episodes | ~5.5 hours |

### Environment Setup

If you don't have conda installed, install [Miniconda](https://docs.anaconda.com/miniconda/install/).

**Preprocessing environment** (grounding pipeline):

```bash
conda create -n grounding python=3.11
conda activate grounding

# On NVIDIA GPUs:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# On macOS (MPS) — use default PyPI, not the CUDA index:
# pip install torch torchvision

pip install transformers accelerate
pip install av pillow numpy scipy pandas pyarrow pyyaml tqdm matplotlib

# Depth Anything 3
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
cd Depth-Anything-3 && pip install -e . && cd ..
```

> **macOS:** If Depth Anything 3 fails to install or preprocessing crashes with a `moviepy` error, see [Troubleshooting](#depth-anything-3-fails-to-install-on-macos-xformers).

**Training environment** (requires different `transformers` version):

```bash
conda create -n training python=3.11
conda activate training

# On NVIDIA GPUs:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# On macOS (MPS) — use default PyPI, not the CUDA index:
# pip install torch torchvision

pip install "transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi" \
    --force-reinstall --no-deps
pip install "tokenizers>=0.21,<0.22" "peft>=0.17.0"
pip install "lerobot @ git+https://github.com/huggingface/lerobot.git"
pip install wandb scipy

# Optional: log in to WandB for training metrics (https://wandb.ai/authorize)
# You can skip this if you don't need experiment tracking.
wandb login
```

### End-to-End Workflow

#### Step 1: Preprocess Dataset (Grounding Pipeline)

Run the perception pipeline on your LeRobot dataset to produce grounded observations. If you don't have your own dataset, see [Try It Yourself: BridgeData V2](#try-it-yourself-bridgedata-v2) to download a public subset.

```bash
conda activate grounding

python -m scripts.preprocess_dataset \
    --dataset_dir /path/to/lerobot/dataset \
    --output_dir /path/to/output \
    --config config/pipeline.yaml \
    --keep_all_loaded
```

| Flag | Description |
|------|-------------|
| `--dataset_dir` | Path to your LeRobot dataset (v2.0 or v3.0) |
| `--output_dir` | Where to save grounded PNGs, raw depth, and metadata |
| `--config` | Path to `config/pipeline.yaml` |
| `--keep_all_loaded` | Keep all models on GPU simultaneously (~40GB VRAM, faster) |
| `--camera` | Process one camera only (e.g. `observation.images.cam_0`) |
| `--model_id` | Override Cosmos model ID |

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
    --cameras cam_overhead cam_right_wrist \
    --fps 30
```

| Flag | Description |
|------|-------------|
| `--dataset_dir` | Path to the original LeRobot dataset (source of state/action data) |
| `--grounded_dir` | Path to preprocessing output from Step 1 |
| `--output_dir` | Root output directory. Dataset created at `<output_dir>/<repo_id>/` |
| `--repo_id` | Name for the output dataset |
| `--cameras` | Camera names to include (e.g. `cam_overhead cam_right_wrist`) |
| `--fps` | Dataset frame rate (default: 30) |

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

#### Pre-trained Checkpoint

We provide a pre-trained Pi-0 LoRA checkpoint fine-tuned on our grounded pick-and-place dataset (459 episodes, 10K steps). The checkpoint is a LoRA adapter (~36 MB) that loads on top of the `lerobot/pi0_base` foundation model.

***Hardware Requirement:*** This checkpoint is trained for the [OpenArm](https://openarm.dev/) robot with a specific camera setup. To run meaningful inference, you need the same hardware:

| Input | Details |
|-------|---------|
| `cam_overhead` | Overhead camera (480 x 640) |
| `cam_right_wrist` | Right wrist-mounted camera (480 x 640) |
| `observation.state` | 8-DOF joint state |
| **Output** | |
| `action` | 8-DOF joint action (50-step action chunk) |

**Running inference:**

```python
import torch
from lerobot.policies.pi0.modeling_pi0 import PI0Policy

# Load the fine-tuned policy
policy = PI0Policy.from_pretrained("pretrained/")
policy.eval()
policy.to("cuda")  # or "mps" on Mac

# In your robot control loop:
# observation = {
#     "observation.images.cam_overhead": torch.Tensor (1, 3, 480, 640),
#     "observation.images.cam_right_wrist": torch.Tensor (1, 3, 480, 640),
#     "observation.state": torch.Tensor (1, 8),
# }
action = policy.select_action(observation)  # returns (8,) tensor
```

The policy uses MEAN_STD normalization for state/action values. The normalizer stats are bundled with the checkpoint, so no extra configuration is needed. Just call `from_pretrained` and go.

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
  observation_mode: "depth_only"          # "depth_only" or "hybrid"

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
  max_steps: 10000
  warmup_steps: 1000
  mixed_precision: "bf16"
```

---

## Results

### Evaluation: Baseline vs. Grounded Policy

10 runs per model. The apple is placed randomly across a 3x3 grid (one placement per cell, plus an extra in the top-left corner).

| Model | Grasped (G) | Picked Up (P) | Damaged (D) | Knocked off Table (KO) |
| :--- | :---: | :---: | :---: | :---: |
| **pi0 (baseline)** | 0% | 0% | 90% | 20% |
| **Ours (grounded)** | 10% | 20% | 0% | 0% |

> **Key:**
> - **Grasped** — Robot grasped the apple but failed to pick it up
> - **Picked Up** — Robot grasped and lifted the apple but failed to place it in the tray
> - **Damaged** — Robot damaged the apple during the attempt
> - **Knocked off Table** — Robot knocked the apple off the table

The baseline pi0 policy never successfully grasps the object and damages it in 90% of attempts — characteristic of RGB-trained policies that overfit to visual appearance and produce erratic motions under novel placements. The grounded policy achieves 30% manipulation progress (grasp or pick-up) with zero damage and zero knock-offs, demonstrating that spatial grounding produces safer, more controlled behavior.

### Training Metrics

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
│   ├── grounding_pipeline.py           # Orchestrates all models (tracking mode)
│   ├── cosmos_grounder.py              # Cosmos Reason 2 visual grounder + shared types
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
    --num_frames 60
```

---

## Troubleshooting

### Depth Anything 3 fails to install on macOS (xformers)

DA3 lists `xformers` as a dependency, but xformers does not support macOS/MPS. Replace the `pip install -e .` step in [Environment Setup](#environment-setup) with:

```bash
cd Depth-Anything-3
pip install -e . --no-deps
pip install einops omegaconf safetensors huggingface-hub opencv-python-headless addict evo
```

DA3 already has a pure PyTorch fallback for xformers — it will work without it. You'll see pip warnings about missing dependencies (e.g. `e3nn`, `open3d`, `opencv-python`) — these are safe to ignore, as they're only needed for DA3's visualization and 3D reconstruction features, not depth estimation.

After installing, you also need to patch DA3's export module to avoid import errors (`moviepy`, `pycolmap`, etc.) during preprocessing. Edit `Depth-Anything-3/src/depth_anything_3/utils/export/__init__.py` and wrap each import in a try/except:

```python
try:
    from depth_anything_3.utils.export.gs import export_to_gs_ply, export_to_gs_video
except ImportError:
    export_to_gs_ply = None
    export_to_gs_video = None

try:
    from .colmap import export_to_colmap
except ImportError:
    export_to_colmap = None

# ... same pattern for .glb, .depth_vis, .feat_vis, .npz
```

These export modules aren't needed for depth estimation — only for DA3's 3D reconstruction features.

### LeRobot "Repository Not Found" with local datasets

LeRobot expects `repo_id` in a two-part `folder/dataset-name` format (e.g. `local/my-dataset`). If you pass just a name like `my-dataset`, it tries to find it on HuggingFace Hub and fails with a 404.

The fix is to place your dataset inside a subfolder:

```bash
# Move your dataset into a local/ subfolder
mkdir -p ~/data/local
mv ~/data/my-dataset ~/data/local/

# Now train — the script derives repo_id automatically
bash scripts/train_pi0.sh ~/data/local/my-dataset
```

### WandB / HuggingFace login not found during training

If training fails with a WandB or HuggingFace authentication error even though you've already logged in, your credentials may not be visible in the current shell session. This commonly happens when using `tmux`, `screen`, or a new SSH connection. Re-run the login commands in the same shell where you launch training:

```bash
wandb login
huggingface-cli login
bash scripts/train_pi0.sh ~/data/local/my-dataset
```

### Training crashes and won't restart

If training crashes and you try to re-run the same command, LeRobot may fail because the output directory already exists from the previous run. Delete it before retrying:

```bash
rm -rf ./outputs/train_pi0_lora
bash scripts/train_pi0.sh ~/data/local/my-dataset
```
