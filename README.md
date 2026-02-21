# Grounded VLA Training

A pipeline for training Vision-Language-Action (VLA) models using grounded perception on a bimanual robot. Raw RGB camera feeds are transformed into **grounded observations** — colorized masked depth maps highlighting only task-relevant objects — then used to fine-tune [Pi-0](https://www.physicalintelligence.company/blog/pi0) (or Pi-0.5 / Pi-0 Fast) with LoRA adapters via flow matching.

> **Note**: This pipeline is currently a manual, multi-step process. It works but is not yet streamlined — expect to edit paths in scripts, transfer data between machines via GCS, and manage two separate Python environments. Improvements are planned to make this more turnkey.

## Table of Contents

- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [First-Time Setup](#first-time-setup)
- [End-to-End Workflow](#end-to-end-workflow)
  - [Step 0: Record a Dataset](#step-0-record-a-dataset)
  - [Step 1: Prepare Your Dataset](#step-1-prepare-your-dataset)
  - [Step 2: Preprocess (Grounding Pipeline)](#step-2-preprocess-grounding-pipeline)
  - [Step 3: Create Grounded LeRobot Dataset](#step-3-create-grounded-lerobot-dataset)
  - [Step 4: Upload to GCS](#step-4-upload-to-gcs)
  - [Step 5: Set Up Cloud GPU Instance](#step-5-set-up-cloud-gpu-instance)
  - [Step 6: Train on Cloud GPU](#step-6-train-on-cloud-gpu)
  - [Step 7: Download Checkpoint and Run on Robot](#step-7-download-checkpoint-and-run-on-robot)
- [Scripts Reference](#scripts-reference)
- [Hardcoded Paths to Update](#hardcoded-paths-to-update)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)

---

## Architecture

```
RGB Frame + Task Instruction
        |
        v
+-----------------------+
|  Qwen3-VL (2B or 8B)  |  -> Detect objects by role (Effector / Target / Receptacle)
|  Object Grounder       |     Output: bounding boxes in pixel coords
+-----------+-----------+
            |
            v
+-----------------------+
|  SAM3 / SAM3 Video     |  -> Precise instance segmentation masks
|  Segmenter or Tracker  |     per_frame: ~2-3s/frame, tracking: ~0.1-0.3s/frame
+-----------+-----------+
            |
            v
+-----------------------+
|  Depth Anything 3      |  -> Relative depth estimation
|  (DA3-BASE, 120M)      |     Output: [H, W] float32 depth map
+-----------+-----------+
            |
            v
   Apply masks -> zero out background depth
            |
            v
   Colorize (turbo colormap) -> [H, W, 3] uint8
            |
            v
+------------------------------+
|  Grounded Observation (PNG)   |
+--------------+---------------+
               |
               v
+------------------------------+
|  Pi-0 + LoRA (3.3B params)   |  <- Fine-tune with flow matching loss
|  Vision-Language-Action       |     Only ~0.2-0.5% params trainable
+------------------------------+
```

### How It Works

The goal is to transform raw RGB camera frames into **grounded observations** — images where only the task-relevant objects are visible, represented as colorized depth rather than raw pixels. This makes it easier for the downstream policy (Pi-0) to learn spatial relationships without getting distracted by background clutter.

The pipeline has four stages that always run in the same order:

1. **Object Detection (Qwen3-VL)** — A vision-language model receives each RGB frame along with the task instruction (e.g. "pick up the apple and place it in the tray"). It identifies task-relevant objects and outputs bounding boxes with semantic roles: *effector* (gripper/arm), *target* (object to manipulate), and *receptacle* (destination). Think of this as the "what and where" step.

2. **Segmentation (SAM3)** — The bounding boxes from step 1 are fed into SAM3 as box prompts. SAM3 produces precise pixel-level masks for each object — much tighter than the rectangular bounding boxes. This is the "exact shape" step.

3. **Depth Estimation (Depth Anything 3)** — A monocular depth model estimates relative depth for the **entire unmasked frame**. This is important: depth runs on the full image so the relative depth values are meaningful (near vs. far is computed with full scene context). The masks from step 2 are applied **after** depth estimation to zero out the background. If we masked first, the depth model would have no spatial context and the values would be meaningless.

4. **Colorization & Composition** — The masked depth map is colorized using a turbo colormap (blue = near, red = far) and saved as the final grounded observation PNG. In `hybrid` mode, the colorized depth is placed side-by-side with the original RGB.

#### Two segmentation modes

- **Per-frame mode** — Runs all four stages on every single frame. Accurate but slow (~7-8s per frame) because Qwen and SAM are expensive.

- **Tracking mode** — Runs Qwen + SAM only on **keyframes** (every 30th frame). Between keyframes, SAM3 Video propagates the masks temporally — it tracks the objects across frames using motion and appearance cues, similar to how video object tracking works. Depth still runs on every frame. This is 3-5x faster (~0.15-0.5s per frame) with minimal quality loss.

---

## Prerequisites

### Hardware

- **Local machine** (preprocessing + recording): NVIDIA GPU with 12GB+ VRAM (26GB+ if using `--keep_all_loaded` which keeps all models in memory at the same time instead of offloading and reloading cycles)
- **Cloud instance** (training): H100/H200 recommended for full training runs
- **Robot** (recording + inference): NVIDIA GPU with 16GB+ VRAM, CAN bus interfaces, USB cameras

### Software

- Python 3.11
- Conda (Miniconda or Anaconda)
- NVIDIA drivers + CUDA 12.4+
- `gcloud` CLI (for GCS transfers)
- Git

### Related Repositories

| Repo | Purpose | Where |
|------|---------|-------|
| **This repo** (`grounded_vla_training`) | Preprocessing, dataset creation, training scripts | Your working copy |
| **[OpenArm](https://github.com/synthrails/openarm)** | Robot control, teleoperation, dataset recording, policy inference | Cloned separately (e.g. `~/openarm`) |
| **[LeRobot](https://github.com/huggingface/lerobot)** | Dataset format, training framework, policy implementations | Cloned separately (e.g. `~/lerobot`) |

---

## First-Time Setup

### 1. Clone the repos

```bash
# This repo
git clone <this-repo-url> ~/grounded_vla_training

# LeRobot (needed for dataset tools and training)
git clone https://github.com/huggingface/lerobot.git ~/lerobot

# OpenArm (needed for recording and robot control)
git clone <openarm-repo-url> ~/openarm
```

### 2. Create the preprocessing environment

The grounding pipeline (Qwen3-VL + SAM3 + Depth Anything 3) needs the latest `transformers`. Name this environment whatever you like.

```bash
conda create -n grounding python=3.11
conda activate grounding

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install transformers accelerate
pip install pyav pillow numpy scipy pandas pyarrow pyyaml tqdm

# Depth Anything 3 — install from source
cd ~/grounded_vla_training
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
cd Depth-Anything-3 && pip install -e .
```

### 3. Create the training environment

Training uses a custom `transformers` fork (`fix/lerobot_openpi`) that conflicts with the latest release, so it needs a separate environment.

```bash
conda create -n training python=3.11
conda activate training

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi" \
    --force-reinstall --no-deps
pip install "tokenizers>=0.21,<0.22"
pip install "peft>=0.17.0"
pip install wandb matplotlib tqdm pyyaml scipy
pip install pyav pillow numpy pandas pyarrow

# Install lerobot (editable)
cd ~/lerobot
pip install -e .
```

### 4. Set up GCS (for cloud training)

```bash
# Install gcloud CLI: https://cloud.google.com/sdk/docs/install
gcloud auth login
gcloud config set project <your-project-id>

# Create a bucket (once) (not needed in this case)
gsutil mb gs://your-bucket-name
```

### 5. Update hardcoded paths in scripts

Several scripts contain hardcoded paths that must be updated to match your system. See [Hardcoded Paths to Update](#hardcoded-paths-to-update) for the full list.

---

## End-to-End Workflow

> **Current state**: This is a manual, multi-step process involving local preprocessing, GCS uploads, cloud VM setup, and manual training commands. It is functional but will be streamlined in future iterations.

Here is the complete pipeline from raw robot data to a trained model running on the robot.

### Step 0: Record a Dataset (Also present in openarm repo, this will be removed in the future. If training, skip this step)

Datasets are recorded using the **OpenArm** teleoperation system. This uses a leader-follower setup where you physically move the leader arm and the follower arm mirrors your movements while cameras capture the scene.

#### Hardware setup

1. Connect both CAN buses (leader arm on `can0`, follower arm on `can1`)
2. Attach USB cameras (e.g. right wrist, left wrist, overhead) — note the `/dev/video` indices
3. Power on the motors

#### Recording command

```bash
cd ~/openarm

python -m openarm.damiao.monitor \
    --teleop \
    --follow can0:left:can1:right \
    --cameras 0 2 4 \
    --record \
    --dataset-name pick_apple \
    --output-dir ./datasets \
    --task "pick up the apple and place it in the tray" \
    --fps 30 \
    --home \
    --rerun
```

#### Key flags

| Flag | Description |
|------|-------------|
| `--teleop` | Enable teleoperation (motors respond to leader arm) |
| `--follow can0:left:can1:right` | Leader-follower mapping. Mirror mode is automatic when positions differ (left->right) |
| `--cameras 0 2 4` | `/dev/video` indices for the cameras to record |
| `--record` | Enable LeRobot v3.0 dataset recording |
| `--dataset-name` | Name for the output dataset directory |
| `--output-dir` | Parent directory for datasets (default: `./datasets`) |
| `--task` | Task description embedded in the dataset metadata |
| `--tasks` | Path to a text file with one task per line (for per-episode task switching) |
| `--fps` | Recording frame rate in Hz (default: 30) |
| `--home` | Move arms to ready position before starting |
| `--home-config` | Path to a JSON waypoint file for custom homing trajectories |
| `--rerun` | Enable Rerun visualization (live 3D view of joint angles and camera feeds) |
| `--gravity` | Enable gravity compensation (MIT control mode only) |

#### Keyboard controls during recording

| Key | Action |
|-----|--------|
| `R` | **Start** a new episode / **Save** the current episode |
| `D` | **Discard** the current episode (data is not saved) |
| `P` | **Pause** / **Resume** recording |
| `T` | Switch task description (when using `--tasks` file) |
| `1-9` | Quick-select task by number |
| `H` | Re-home the arms mid-session |
| `Q` | Quit (finalizes dataset and exits) |

#### Workflow

1. Run the command above — the arms will home (if `--home` is set) and then release the leaders
2. Press **R** to start recording, then physically guide the leader arm through the task
3. Press **R** again to save the episode, or **D** to discard and retry
4. Repeat for as many episodes as needed
5. Press **Q** to finalize — this writes all parquet files, video files, and metadata

The output is a complete LeRobot v3.0 dataset ready for Step 1.

#### Verifying a recorded dataset

```bash
cd ~/openarm

# Terminal visualization (prints joint positions + frame info)
python -m openarm.damiao.replay_dataset --dataset ./datasets/pick_apple

# Rerun visualization (recommended — shows camera feeds + joint plots)
python -m openarm.damiao.replay_dataset --dataset ./datasets/pick_apple --rerun

# Replay on the actual robot (CAUTION — robot will move!)
python -m openarm.damiao.replay_dataset --dataset ./datasets/pick_apple --replay
```

> **Camera ID warning**: USB camera device IDs (`/dev/video0`, `/dev/video2`, etc.) can change when you power-cycle the robot or unplug/replug cameras. If you record multiple sessions on different days, the same `--cameras` indices may map to different physical cameras. Always verify camera assignments before merging datasets (see Step 1).

---

### Step 1: Prepare Your Dataset

Your data should be in [LeRobot v3.0 format](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) (This is also subject to change, talk to Abhi about why we used this format and the problems)

```
dataset/
├── meta/
│   ├── info.json              # Metadata (fps, dimensions, features)
│   ├── stats.json             # Normalization statistics
│   ├── tasks.parquet          # Task descriptions
│   └── episodes/chunk-000/    # Episode boundaries and per-episode stats
├── data/chunk-000/            # Parquet files with state, action, timestamps
└── videos/                    # MP4 video per camera
    ├── observation.images.cam_0/chunk-000/file-000.mp4
    ├── observation.images.cam_2/chunk-000/file-000.mp4
    └── observation.images.cam_4/chunk-000/file-000.mp4
```

#### Merging multiple datasets

If you recorded data across multiple sessions, you can merge them using lerobot's built-in aggregation:

```python
from pathlib import Path
from lerobot.datasets.aggregate import aggregate_datasets

aggregate_datasets(
    repo_ids=["session_1", "session_2", "session_3"],
    aggr_repo_id="merged_dataset",
    roots=[Path("datasets/session_1"), Path("datasets/session_2"), Path("datasets/session_3")],
    aggr_root=Path("datasets/merged_dataset"),
)
```

> **Camera ID warning**: USB camera IDs (`/dev/video0`, `/dev/video2`, etc.) can change across power cycles. Before merging, extract a sample frame from each camera in each dataset to verify that the same `cam_X` key maps to the same physical camera. If they don't match, you'll need to remap camera names before merging (rename video directories, update episode parquet columns, and update `info.json` features).

#### Exploring a dataset

Understand the structure and statistics before processing:

```bash
conda activate training
python -m scripts.explore_dataset --dataset_dir /path/to/dataset
```

### Step 2: Preprocess (Grounding Pipeline)

This step runs the full perception pipeline (Qwen3-VL -> SAM3 -> Depth Anything 3) on every frame of your dataset to produce grounded observations.

```bash
conda activate grounding
cd ~/grounded_vla_training

python -m scripts.preprocess_dataset \
    --dataset_dir /path/to/dataset \
    --output_dir /path/to/output \
    --config config/pipeline.yaml \
    --segmentation_mode tracking \
    --keep_all_loaded
```

#### Key flags

| Flag | Description |
|------|-------------|
| `--dataset_dir` | Path to your LeRobot dataset |
| `--output_dir` | Where to save grounded PNGs, raw depth, and metadata |
| `--config` | Path to `config/pipeline.yaml` |
| `--camera` | Process only one camera (e.g. `observation.images.cam_0`). Default: all cameras |
| `--segmentation_mode` | `per_frame` (slower, most accurate) or `tracking` (3-5x faster) |
| `--observation_mode` | `depth_only` (default) or `hybrid` (side-by-side depth + RGB) |
| `--model_id` | Qwen model override: `Qwen/Qwen3-VL-2B-Instruct` (faster) or `Qwen/Qwen3-VL-8B-Instruct` (default, more accurate) |
| `--keep_all_loaded` | Keep all models on GPU simultaneously (~40GB VRAM). Faster but uses more memory |

#### Output structure

```
output/
├── grounded/                  # Colorized masked depth PNGs [480, 640, 3]
│   ├── cam_0_frame000000.png
│   ├── cam_0_frame000001.png
│   ├── cam_2_frame000000.png
│   └── ...
├── depth_raw/                 # Raw masked depth arrays [480, 640] float32
│   ├── cam_0_frame000000.npy
│   └── ...
├── meta/                      # Per-frame JSON metadata
│   ├── cam_0_frame000000.json  # {success, n_objects, timings, objects, ...}
│   └── ...
├── errors.log                 # Any errors encountered
└── preprocessing_summary.json # Overall statistics
```

> **Resumable**: If interrupted, just re-run the same command. It automatically skips frames that already have output files.

#### Testing before full preprocessing

Verify the pipeline works on a few frames first:

```bash
conda activate grounding

# Test the full pipeline on 3 frames
python -m scripts.test_perception \
    --dataset_dir /path/to/dataset \
    --stage full \
    --num_frames 3

# Test tracking mode on one episode
python -m scripts.test_perception \
    --dataset_dir /path/to/dataset \
    --stage tracking \
    --episode 0 \
    --max_frames 30
```

### Step 3: Create Grounded LeRobot Dataset

This step combines the grounded PNGs from Step 2 with the original state/action data to create a self-contained LeRobot dataset ready for training.

```bash
conda activate training
cd ~/grounded_vla_training

python -m scripts.create_grounded_lerobot_dataset \
    --dataset_dir /path/to/original/dataset \
    --grounded_dir /path/to/preprocessed/output \
    --output_dir /path/to/output \
    --repo_id my-grounded-dataset \
    --cameras cam_right_wrist cam_overhead \
    --joint_range 8 16
```

> **Note**: This script has a hardcoded `sys.path.insert` for lerobot. You must update it to point to your lerobot installation. See [Hardcoded Paths to Update](#hardcoded-paths-to-update).

#### Key flags

| Flag | Description |
|------|-------------|
| `--dataset_dir` | Path to original LeRobot dataset (source of state/action data) |
| `--grounded_dir` | Path to preprocessing output from Step 2 |
| `--output_dir` | Root output directory. Dataset created at `<output_dir>/<repo_id>/` |
| `--repo_id` | Name for the output dataset |
| `--cameras` | Short camera names to include (e.g. `cam_right_wrist cam_overhead`). Must match the names used in the dataset's `observation.images.*` keys (without the prefix) |
| `--joint_range` | Joint index range to keep. `8 16` = joints 8-15 (right arm only, 8-DOF). Omit to keep all joints |
| `--skip_tasks` | Task descriptions to exclude (exact match) |
| `--fps` | Dataset FPS (default: 30) |

#### What it does

1. Loads state/action data from the original dataset parquets
2. For each frame, loads the grounded PNG from the preprocessed output
3. If a frame's grounded PNG is missing or failed, uses the last good frame ("stale fill") — at most ~33ms stale at 30fps
4. Episode boundaries reset the stale tracker; a black placeholder is used if the first frame is missing
5. Slices joints to the specified range (e.g. right arm only)
6. Outputs a new LeRobot image dataset with grounded observations stored as PNG images

#### Output structure

```
my-grounded-dataset/
├── meta/
│   ├── info.json
│   ├── stats.json
│   ├── tasks.parquet
│   └── episodes/chunk-000/
├── data/chunk-000/            # Parquet with state, action, image paths
└── images/                    # Grounded observation PNGs
    ├── observation.images.cam_right_wrist/
    └── observation.images.cam_overhead/
```

### Step 4: Upload to GCS

> **Why GCS?** Cloud GPU instances typically don't have persistent storage between sessions, and datasets can be many gigabytes. GCS acts as durable intermediate storage. This manual upload/download flow is the current approach — future versions will streamline this.

From your local machine, upload the grounded dataset and the lerobot source code:

```bash
# Authenticate (opens browser, one-time)
gcloud auth login

# Upload the grounded LeRobot dataset from Step 3
gsutil -m cp -r /path/to/my-grounded-dataset gs://your-bucket/datasets/

# Upload lerobot source (only needed once, or when lerobot is updated)
cd ~/lerobot
tar czf /tmp/lerobot.tar.gz -C src lerobot
gsutil cp /tmp/lerobot.tar.gz gs://your-bucket/
```

If your auth token has expired, you'll see a "Reauthentication required" error — just run `gcloud auth login` again.

### Step 5: Set Up Cloud GPU Instance

SSH into your cloud GPU instance

#### Install google cloud cli from here
Instructions: https://docs.cloud.google.com/sdk/docs/install-sdk

TLDR (Run the following commands in terminal one after the other):

1. ```curl -O https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz```

2. ```tar -xf google-cloud-cli-linux-x86_64.tar.gz```

3. ```./google-cloud-sdk/install.sh``` (Make sure to set the path variable when it asks)

4. ```gcloud init``` (Follow auth instructions)

##### Upload local training codebase to google cloud

```
tar czf /tmp/grounded_vla_training.tar.gz \
      --exclude='outputs' \
      --exclude='Depth-Anything-3' \
      --exclude='__pycache__' \
      --exclude='.git' \
      -C /home/synthrails grounded_vla_training
```

```
gsutil cp /tmp/grounded_vla_training.tar.gz gs://grounded-vla-training/
```

##### Pull codebase in cloud instance

```
gsutil cp gs://grounded-vla-training/grounded_vla_training.tar.gz /tmp/
tar xzf /tmp/grounded_vla_training.tar.gz -C ~/
```

##### Pull the dataset in cloud instance
```
mkdir -p ~/data

gsutil -m cp -r gs://grounded-vla-training/datasets/grounded-pick-apple-merged/ ~/data/
```

##### Login to wandb
```
wandb login
```


#### Run setup

```
bash scripts/setup_cloud.sh
```

> **Important**: `setup_cloud.sh` has hardcoded GCS bucket names and dataset names. Edit the variables at the top of the script to match your setup before running. See [Hardcoded Paths to Update](#hardcoded-paths-to-update).

#### Verify dataset downloaded correctly

```bash
# Check dataset structure
ls ~/data/my-grounded-dataset/

# Fix double-nesting that gsutil sometimes creates
if [ -d ~/data/my-grounded-dataset/my-grounded-dataset/data ]; then
    mv ~/data/my-grounded-dataset/my-grounded-dataset/* ~/data/my-grounded-dataset/
    rmdir ~/data/my-grounded-dataset/my-grounded-dataset
fi
```

### Step 6: Train on Cloud GPU

Run training inside a tmux session so it survives SSH disconnects.

```bash
# Start a tmux session
tmux new -s train

# The venv auto-activates, but just in case:
source ~/venv/bin/activate

# Log into huggingface-cli (Need it to access pali-gemma which pi0 relies on)
pip install huggingface_hub
huggingface-cli login  

# Run training
python3 -m lerobot.scripts.lerobot_train \
    --policy.type=pi0 \
    --policy.pretrained_path=lerobot/pi0_base \
    --policy.push_to_hub=false \
    --dataset.repo_id=my-grounded-dataset \
    --dataset.root=$HOME/data/my-grounded-dataset \
    --output_dir=$HOME/outputs/train_pi0 \
    --batch_size=32 \
    --steps=10000 \
    --save_freq=2000 \
    --log_freq=100 \
    --wandb.enable=true \
    --wandb.project=grounded-vla \
    --wandb.notes="PI0 LoRA, right arm, 2 cameras" \
    --peft.method_type=LORA \
    --peft.target_modules='["q_proj","k_proj","v_proj","o_proj"]'
```

#### tmux controls

| Action | Keys |
|--------|------|
| Detach (leave training running) | `Ctrl+B`, then `D` |
| Reattach later | `tmux attach -t train` |
| List sessions | `tmux ls` |

##### In case you get cuda out of memory errors, decrease the batch size
```
nvidia-smi # check what process is taking up memory and how much memory is being used

kill -9 <pid> # kill the process taking up memory
```

Monitor the system metrics in weights and biases dashboard to optimize training

#### Resume from checkpoint

If training was interrupted:

```bash
python3 -m lerobot.scripts.lerobot_train \
    --resume \
    --config_path=$HOME/outputs/train_pi0/checkpoints/last/pretrained_model/train_config.json
```

#### Model options

| Model | `--policy.type` | `--policy.pretrained_path` | Notes |
|-------|-----------------|---------------------------|-------|
| Pi-0 | `pi0` | `lerobot/pi0_base` | Recommended baseline |
| Pi-0.5 | `pi0_5` | `lerobot/pi05_base` | Best convergence, more memory |
| Pi-0 Fast | `pi0_fast` | `lerobot/pi0fast-base` | Faster inference, harder to train |

#### Local training (alternative)

If you have a local GPU with enough memory, you can skip the GCS/cloud steps entirely.

**Option A** — Direct training (loads raw dataset + preprocessed output, no grounded dataset needed):

```bash
conda activate training
cd ~/grounded_vla_training

bash scripts/train_grounded.sh pi0 \
    --dataset_dir /path/to/original/dataset \
    --preprocessed_dir /path/to/preprocessed/output
```

> **Note**: `train_grounded.sh` uses `conda run -n env1` internally. Edit the script to match your environment name. See [Hardcoded Paths to Update](#hardcoded-paths-to-update).

**Option B** — LeRobot native training (uses the grounded dataset from Step 3):

```bash
conda activate training

python3 -m lerobot.scripts.lerobot_train \
    --policy.type=pi0 \
    --policy.pretrained_path=lerobot/pi0_base \
    --policy.push_to_hub=false \
    --dataset.repo_id=my-grounded-dataset \
    --dataset.root=/path/to/my-grounded-dataset \
    --output_dir=./outputs/train_pi0 \
    --batch_size=8 \
    --steps=10000 \
    --save_freq=2000 \
    --log_freq=100 \
    --wandb.enable=false \
    --peft.method_type=LORA \
    --peft.target_modules='["q_proj","k_proj","v_proj","o_proj"]'
```

### Step 7: Download Checkpoint and Run on Robot

#### 7a. Transfer checkpoint via GCS

```bash
# On the cloud VM — upload checkpoint to GCS
gsutil -m cp -r ~/outputs/train_pi0/checkpoints/last \
    gs://your-bucket/checkpoints/my-model/

# On your local machine — download from GCS
gsutil -m cp -r gs://your-bucket/checkpoints/my-model/last \
    ~/checkpoints/my-model/
```

#### Checkpoint structure

```
checkpoints/last/pretrained_model/
├── adapter_config.json              # PEFT LoRA config (points to base model)
├── adapter_model.safetensors        # LoRA weights (~35 MB)
├── config.json                      # Policy config (features, action dim, etc.)
├── policy_preprocessor.json         # Normalization pipeline config
├── policy_postprocessor.json
├── policy_preprocessor_step_*.safetensors
├── policy_postprocessor_step_*.safetensors
├── train_config.json                # Full training config (for resume)
└── README.md                        # Model card
```

#### 7b. Deploy on the robot

```bash
cd ~/openarm

python -m openarm.damiao.run_policy \
    --policy ~/checkpoints/my-model/last/pretrained_model \
    --cameras 0 5 \
    --camera-names camera1 camera3 \
    --right-arm-only \
    --task "Pick up the apple and place it in the tray"
```

| Flag | Description |
|------|-------------|
| `--policy` | Path to checkpoint directory containing `adapter_config.json` |
| `--cameras` | `/dev/video` indices for the cameras |
| `--camera-names` | Names matching the features in the training dataset |
| `--right-arm-only` | Only control the right arm (8-DOF). Left arm holds home position |
| `--task` | Task instruction (must match what was used in training) |

---

## Scripts Reference

### Preprocessing & Data

| Script | Description |
|--------|-------------|
| `scripts/preprocess_dataset.py` | Run the grounding pipeline on an entire dataset. Produces grounded PNGs + raw depth + metadata |
| `scripts/create_grounded_lerobot_dataset.py` | Combine grounded PNGs + original state/action into a self-contained LeRobot dataset for training |
| `scripts/explore_dataset.py` | Analyze a LeRobot dataset — frame counts, action/state dims, sample frames, timeseries |
| `scripts/test_perception.py` | Test the perception pipeline on sample frames. Stages: `qwen`, `sam`, `depth`, `full`, `tracking` |
| `scripts/benchmark_grounders.py` | Benchmark different grounder models (Qwen 2B vs 8B, etc.) |

### Training

| Script | Description |
|--------|-------------|
| `scripts/train_grounded.sh` | Unified local training script. Usage: `bash scripts/train_grounded.sh <pi0\|pi0fast\|pi0_5> --dataset_dir ... --preprocessed_dir ...` |
| `scripts/train_pi0.sh` | Local Pi-0 LoRA training using `lerobot.scripts.lerobot_train` |
| `scripts/train_pi0fast.sh` | Local Pi-0 Fast LoRA training |
| `scripts/train_pi05.sh` | Local Pi-0.5 LoRA training |
| `scripts/train_pi0fast_grounded.sh` | Pi-0 Fast training with grounded dataset + extra hyperparameter tuning |

### Cloud

| Script | Description |
|--------|-------------|
| `scripts/setup_cloud.sh` | One-time cloud GPU VM setup. Installs deps, downloads code + data from GCS, creates venv |

### Utilities

| Script | Description |
|--------|-------------|
| `scripts/make_episode_video.py` | Render a video of one episode from grounded frames |

---

## Hardcoded Paths to Update

> Several scripts contain absolute paths and environment names from the original development machine. **You must update these before running.** This section lists every hardcoded value that needs changing.

### Conda environment name

The following shell scripts use `conda run -n env1`. Change `env1` to whatever you named your training environment:

| File | Line(s) |
|------|---------|
| `scripts/train_grounded.sh` | Lines 61, 67 |
| `scripts/train_pi0.sh` | Line 7 |
| `scripts/train_pi0fast.sh` | Line 7 |
| `scripts/train_pi05.sh` | Line 7 |
| `scripts/train_pi0fast_grounded.sh` | Line 42 |

### Dataset root paths

These scripts have a hardcoded `DATASET_ROOT` pointing to a specific dataset. Update to your own dataset path:

| File | Line | Current value |
|------|------|---------------|
| `scripts/train_pi0.sh` | 4 | `/home/synthrails/grounded_vla_training/outputs/grounded-grab-things-lerobot` |
| `scripts/train_pi0fast.sh` | 4 | (same) |
| `scripts/train_pi05.sh` | 4 | (same) |
| `scripts/train_pi0fast_grounded.sh` | 25 | (same) |

### LeRobot source path

| File | Line | Current value | Change to |
|------|------|---------------|-----------|
| `scripts/create_grounded_lerobot_dataset.py` | 35 | `sys.path.insert(0, "/home/synthrails/lerobot/src")` | Your lerobot path (e.g. `~/lerobot/src`) |
| `scripts/train_pi0fast_grounded.sh` | 43 | `python /home/synthrails/lerobot/src/lerobot/scripts/lerobot_train.py` | Use `python -m lerobot.scripts.lerobot_train` instead |

### Default output/config paths in Python scripts

These use absolute defaults in `argparse`. They still work if you pass explicit `--output_dir` / `--config` flags, but if you want the defaults to work, update them:

| File | Line | Variable |
|------|------|----------|
| `scripts/preprocess_dataset.py` | 1004 | `--config` default |
| `scripts/test_perception.py` | 718 | `--output_dir` default |
| `scripts/explore_dataset.py` | 252 | `--output_dir` default |
| `scripts/benchmark_grounders.py` | 346 | `--output_dir` default |
| `scripts/make_episode_video.py` | 8-9 | `grounded_dir` and `output_dir` |

### GCS bucket in `setup_cloud.sh`

| File | Line | Current value | Change to |
|------|------|---------------|-----------|
| `scripts/setup_cloud.sh` | 13 | `GCS_BUCKET="gs://grounded-vla-training"` | Your GCS bucket |
| `scripts/setup_cloud.sh` | 37 | `grounded-grab-things-lerobot` (dataset name) | Your dataset name |

---

## Configuration

### `config/pipeline.yaml` — Perception Pipeline

Controls the grounding pipeline (Qwen, SAM3, DA3).

```yaml
qwen_grounder:
  model_id: "Qwen/Qwen3-VL-8B-Instruct"  # or 2B for speed
  dtype: "bfloat16"
  max_new_tokens: 1024

sam_segmenter:
  model_id: "facebook/sam3"
  threshold: 0.5

depth_estimator:
  model_id: "depth-anything/DA3-BASE"      # 120M params, ~23ms/frame

pipeline:
  observation_mode: "hybrid"               # "depth_only" or "hybrid" (side-by-side)
  segmentation_mode: "per_frame"           # "per_frame" or "tracking"
  camera: null                             # null = all cameras, or specify one
  depth_colormap: "turbo"

tracking:
  keyframe_interval: 30                    # Re-run Qwen every N frames
  wrist_keyframe_interval: 15              # Override for wrist cameras
  camera_types:                            # Per-camera: "static" or "wrist"
    cam_overhead: "static"
    cam_right_wrist: "wrist"
```

### `config/training_pi0.yaml` — Training (Pi-0)

Controls the LoRA fine-tuning. Separate configs exist for each model variant (`training_pi0fast.yaml`, `training_pi0_5.yaml`).

```yaml
model:
  policy_type: "pi0"
  checkpoint: "lerobot/pi0_base"
  lora_rank: 16
  lora_alpha: 32
  lora_target_modules: null                # null = all linear layers

training:
  learning_rate: 1.0e-5
  batch_size: 128
  max_steps: 50000
  warmup_steps: 1000
  mixed_precision: "bf16"
  gradient_clip_max_norm: 1.0

data:
  action_chunk_size: 50                    # 50-step action chunks
  cameras: null                            # null = all, or ["observation.images.cam_overhead"]

logging:
  wandb_project: "grounded-vla"
  checkpoint_every: 5000
```

---

## Project Structure

```
grounded_vla_training/
├── config/
│   ├── pipeline.yaml                # Perception pipeline config
│   ├── training.yaml                # Base training config
│   ├── training_pi0.yaml            # Pi-0 specific training config
│   ├── training_pi0fast.yaml        # Pi-0 Fast specific config
│   └── training_pi0_5.yaml          # Pi-0.5 specific config
├── perception/
│   ├── grounding_pipeline.py        # Orchestrates all models (per_frame & tracking modes)
│   ├── qwen_grounder.py             # Qwen3-VL object detection + localization
│   ├── sam_segmenter.py             # SAM3 per-frame instance segmentation
│   ├── sam_tracker.py               # SAM3 Video streaming tracker
│   ├── depth_estimator.py           # Depth Anything 3 metric depth
│   └── visualize.py                 # Visualization utilities
├── training/
│   ├── train.py                     # Main training loop (DDP, W&B, checkpointing)
│   ├── dataset.py                   # PyTorch dataset for grounded observations
│   └── model.py                     # Pi-0 + LoRA wrapper, flow matching loss
├── scripts/
│   ├── preprocess_dataset.py        # Run grounding pipeline on entire dataset
│   ├── create_grounded_lerobot_dataset.py  # Build grounded LeRobot dataset
│   ├── explore_dataset.py           # Analyze a LeRobot dataset
│   ├── test_perception.py           # Test pipeline on sample frames
│   ├── benchmark_grounders.py       # Benchmark grounder models
│   ├── make_episode_video.py        # Render video from grounded frames
│   ├── train_grounded.sh            # Unified local training script
│   ├── train_pi0.sh                 # Local Pi-0 training
│   ├── train_pi05.sh                # Local Pi-0.5 training
│   ├── train_pi0fast.sh             # Local Pi-0 Fast training
│   ├── train_pi0fast_grounded.sh    # Pi-0 Fast grounded training
│   └── setup_cloud.sh              # Cloud VM one-time setup
├── utils/
│   └── device.py                    # Centralized device selection (cuda/mps/cpu)
├── Depth-Anything-3/               # DA3 source (git clone, editable install)
└── outputs/                         # Training outputs, checkpoints
```

### Related: OpenArm repo (dataset recording + robot control)

The OpenArm repo is a separate codebase used for recording datasets (Step 0) and deploying trained policies (Step 7):

```
openarm/
├── openarm/damiao/
│   ├── monitor.py              # Teleoperation + dataset recording
│   ├── lerobot_logger.py       # BimanualLeRobotRecorder — writes LeRobot v3.0 format
│   ├── run_policy.py           # Deploy trained checkpoints on the robot
│   └── replay_dataset.py       # Replay and verify recorded datasets
└── datasets/                   # Recorded datasets live here by default
```

---

## Observation Modes

### `depth_only`

The grounded observation is a single colorized masked depth image. All RGB information is discarded.

```
+------------------------+
|                        |
|   Colorized Masked     |
|   Depth (turbo)        |
|   [H, W, 3]            |
|                        |
+------------------------+
```

### `hybrid`

Side-by-side composite: grounded depth (left) + original RGB (right). Preserves texture and appearance cues while still providing grounded depth.

```
+------------+-----------+
|            |           |
|  Colorized |  Original |
|  Masked    |  RGB      |
|  Depth     |  Image    |
|            |           |
+------------+-----------+
         [H, W, 3]
```

---

## Segmentation Modes

### `per_frame` (default)

Runs Qwen3-VL + SAM3 independently on every frame. Most accurate but slowest.

### `tracking`

Runs Qwen3-VL on keyframes only, then uses SAM3 Video to stream masks across frames. 3-5x faster.

| | Per-Frame | Tracking |
|---|---|---|
| Qwen calls | Every frame | ~1 per 30 frames |
| SAM cost/frame | ~2-3s | ~0.1-0.3s |
| Best for | Small datasets, accuracy | Large datasets, speed |

---

## Training Details

### Model

The base model is Pi-0 (~3.3B parameters): PaliGemma VLM backbone (SigLIP + Gemma 2B) with a separate Gemma action expert (~300M params). LoRA adapters are applied to attention projections (q/k/v/o), making only ~9M parameters trainable (~0.27%).

### Flow Matching Loss

```
t ~ Uniform(0, 1)
e ~ Normal(0, I)
x_t = (1 - t) * e + t * target_action    # interpolation
v_target = target_action - e               # true velocity
loss = MSE(model(x_t, t, obs, instr), v_target)
```

### Expected Results

| Model | Loss at 10K steps | Notes |
|-------|-------------------|-------|
| Pi-0 | ~0.12 | Good baseline |
| Pi-0.5 | ~0.09 | Best convergence |
| Pi-0 Fast | ~5.5 | Poor convergence, not recommended |

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'datasets'`
You're running a training/dataset-creation script in the preprocessing environment. Switch to your training environment (the one with lerobot installed).

### `ModuleNotFoundError: No module named 'depth_anything_3'`
Depth Anything 3 needs to be installed in your preprocessing environment:
```bash
conda activate grounding
cd ~/grounded_vla_training/Depth-Anything-3
pip install -e .
```

### `Reauthentication required` during `gsutil` upload
Your GCS auth token expired. Re-authenticate:
```bash
gcloud auth login
```

### OOM during preprocessing
- Drop `--keep_all_loaded` (uses ~24GB instead of ~40GB)
- Use `--camera observation.images.cam_0` to process one camera at a time
- Use `--model_id Qwen/Qwen3-VL-2B-Instruct` (smaller Qwen model)

### Preprocessing interrupted
Just re-run the same command. It automatically skips already-processed frames.

### Camera IDs changed between recording sessions
USB camera device IDs (`/dev/video0`, etc.) can shuffle across power cycles. Extract sample frames from each dataset to verify which `cam_X` maps to which physical camera, then remap before merging. See [Step 1](#step-1-prepare-your-dataset).

### W&B not configured
```bash
wandb login
# or
export WANDB_API_KEY=your-key
```

### Script fails with hardcoded path errors
Many scripts have paths from the original development machine baked in. See [Hardcoded Paths to Update](#hardcoded-paths-to-update) for every path that needs changing.
