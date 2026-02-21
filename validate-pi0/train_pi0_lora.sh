#!/usr/bin/env bash
# =============================================================================
# Pi0 LoRA Fine-Tuning Script for local pick_apple_merged dataset
# Target: A100 80GB (school SLURM cluster)
# Uses PEFT/LoRA for parameter-efficient fine-tuning
# Includes 10% validation holdout for overfitting detection
# Continues training from existing checkpoints, to start from scratch, 
# just delete resume=true and config_path
# =============================================================================
set -eo pipefail

# =============================================================================
# PREREQUISITES (do these manually on the login node before submitting):
#   1. Install Miniconda
#   2. conda create -y -n lerobot python=3.10
#   3. conda activate lerobot
#   4. conda install -y ffmpeg -c conda-forge
#   5. git clone https://github.com/huggingface/lerobot.git
#   6. cd lerobot && pip install -e ".[pi,peft]" && cd ..
#      NOTE: the "peft" extra is required for LoRA support
#   7. Place local/pick_apple_merged/ directory in the working directory
#   8. wandb login
#   9. huggingface-cli login
# =============================================================================

# ---- Configuration ----
DATASET_REPO="local/pick_apple_merged"
LOCAL_DATA_ROOT="./local/pick_apple_merged"
OUTPUT_DIR="./outputs/pi0_pick_apple_lora"
JOB_NAME="pi0_pick_apple_lora"
PRETRAINED="lerobot/pi0_base"

# A100 80GB – LoRA uses much less VRAM; batch 16 should be safe now
BATCH_SIZE=16

# Training steps - 298 episodes total, ~268 for training after 10% holdout
STEPS=10000

# W&B logging
USE_WANDB=true

# ---- LoRA Configuration ----
LORA_RANK=16           # rank of LoRA matrices (higher = more capacity, 16-64 typical)
LORA_METHOD="LORA"     # PEFT method type

# ---- Validation Holdout Configuration ----
# 298 episodes total -> 10% holdout = ~30 episodes for validation
# Episodes are randomly shuffled with a fixed seed for reproducibility
TOTAL_EPISODES=298
VAL_RATIO=10  # percent
SPLIT_SEED=42  # fixed seed for reproducible train/val split

echo "============================================="
echo " Pi0 LoRA Training Setup"
echo "============================================="

# ---- Step 0: Preflight checks ----
echo ""
echo "[Step 0] Preflight checks..."

if ! command -v nvidia-smi &>/dev/null; then
    echo "WARNING: nvidia-smi not found. Make sure CUDA drivers are installed."
else
    echo "GPU info:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi

if ! python -c "import lerobot" 2>/dev/null; then
    echo "ERROR: lerobot not installed. Please run the manual setup steps first."
    exit 1
fi
echo "lerobot OK"

if ! python -c "import peft" 2>/dev/null; then
    echo "ERROR: peft not installed. Please run: pip install -e '.[pi,peft]' inside the lerobot directory"
    exit 1
fi
echo "peft OK"

if ! command -v ffmpeg &>/dev/null; then
    echo "ERROR: ffmpeg not found. Please install: conda install -y ffmpeg -c conda-forge"
    exit 1
fi
echo "ffmpeg OK"

# Check that local dataset exists
if [ ! -d "${LOCAL_DATA_ROOT}" ]; then
    echo "ERROR: Local dataset directory not found: ${LOCAL_DATA_ROOT}"
    echo "Make sure local/pick_apple_merged/ is in the current working directory."
    exit 1
fi
echo "Local dataset found: ${LOCAL_DATA_ROOT}"

# ---- Step 1: Compute episode split ----
echo ""
echo "[Step 1] Computing train/val episode split..."

# Calculate split
VAL_COUNT=$(( TOTAL_EPISODES * VAL_RATIO / 100 ))
TRAIN_COUNT=$(( TOTAL_EPISODES - VAL_COUNT ))

# Generate randomized episode lists with a fixed seed
read TRAIN_EPISODES VAL_EPISODES <<< $(python3 -c "
import random
random.seed(${SPLIT_SEED})
all_eps = list(range(${TOTAL_EPISODES}))
random.shuffle(all_eps)
train = sorted(all_eps[:${TRAIN_COUNT}])
val = sorted(all_eps[${TRAIN_COUNT}:])
print('[' + ','.join(map(str, train)) + ']', '[' + ','.join(map(str, val)) + ']')
")

echo "  Total episodes:      ${TOTAL_EPISODES}"
echo "  Training episodes:   ${TRAIN_COUNT} (random, seed=${SPLIT_SEED})"
echo "  Validation episodes: ${VAL_COUNT} (random, seed=${SPLIT_SEED})"

# ---- Step 2: Launch LoRA training ----
echo ""
echo "============================================="
echo " Launching Pi0 LoRA Training"
echo "============================================="
echo " Dataset:       ${DATASET_REPO} (local)"
echo " Pretrained:    ${PRETRAINED}"
echo " Batch size:    ${BATCH_SIZE}"
echo " Steps:         ${STEPS}"
echo " LoRA rank:     ${LORA_RANK}"
echo " Train eps:     ${TRAIN_COUNT} / ${TOTAL_EPISODES} (seed=${SPLIT_SEED})"
echo " Val eps:       ${VAL_COUNT} / ${TOTAL_EPISODES} (seed=${SPLIT_SEED})"
echo " Output dir:    ${OUTPUT_DIR}"
echo "============================================="
echo ""

python lerobot/src/lerobot/scripts/lerobot_train.py \
    --dataset.repo_id="${DATASET_REPO}" \
    --dataset.root="${LOCAL_DATA_ROOT}" \
    --dataset.episodes="${TRAIN_EPISODES}" \
    --dataset.video_backend=pyav \
    --policy.type=pi0 \
    --save_freq=1000 \
    --output_dir="${OUTPUT_DIR}" \
    --job_name="${JOB_NAME}" \
    --policy.repo_id="local/pi0_pick_apple_lora" \
    --policy.pretrained_path="${PRETRAINED}" \
    --policy.gradient_checkpointing=true \
    --policy.dtype=bfloat16 \
    --policy.device=cuda \
    --batch_size="${BATCH_SIZE}" \
    --steps="${STEPS}" \
    --peft.method_type="${LORA_METHOD}" \
    --peft.r="${LORA_RANK}" \
    --wandb.enable="${USE_WANDB}"\
    --resume=true\
    --config_path="/Users/910586656/segmented-vla-dec31/benchmarks/outputs/pi0_pick_apple_lora/checkpoints/last/pretrained_model/train_config.json" \

# NOTE: --policy.compile_model is removed because torch.compile and PEFT/LoRA
# can conflict (recompilation on every step). If training is too slow, you can
# try adding it back, but expect warnings.
#
# NOTE: --policy.freeze_vision_encoder and --policy.train_expert_only are
# removed because LoRA handles which parameters are trainable via
# target_modules. By default it targets q_proj, v_proj and the action/state
# projection layers. If you want to customize which layers get LoRA adapters,
# use --peft.target_modules='<regex>'.

echo ""
echo "============================================="
echo " LoRA Training complete!"
echo " Checkpoints saved to: ${OUTPUT_DIR}"
echo "============================================="

# ---- Step 3: Compute validation loss ----
echo ""
echo "============================================="
echo " Computing Validation Loss"
echo "============================================="
echo ""
echo " Running forward pass on held-out episodes..."
echo ""

# This script computes validation loss on the held-out episodes.
# LeRobot does not natively support a val split in the training loop,
# so we compute it post-hoc (or at each checkpoint) using a small script.
DATASET_REPO="${DATASET_REPO}" LOCAL_DATA_ROOT="${LOCAL_DATA_ROOT}" \
OUTPUT_DIR="${OUTPUT_DIR}" TOTAL_EPISODES="${TOTAL_EPISODES}" \
TRAIN_COUNT="${TRAIN_COUNT}" SPLIT_SEED="${SPLIT_SEED}" \
python3 - <<'VALSCRIPT'
import sys
import os
import json
import glob
import torch
from pathlib import Path

# --- Configuration (pulled from shell env) ---
dataset_repo = os.environ.get("DATASET_REPO", "local/pick_apple_merged")
dataset_root = os.environ.get("LOCAL_DATA_ROOT", "./local/pick_apple_merged")
output_dir = os.environ.get("OUTPUT_DIR", "./outputs/pi0_pick_apple_lora")
total_episodes = int(os.environ.get("TOTAL_EPISODES", "298"))
train_count = int(os.environ.get("TRAIN_COUNT", "268"))
split_seed = int(os.environ.get("SPLIT_SEED", "42"))
batch_size = 4  # smaller for eval to be safe on memory

# Reproduce the same randomized split
import random
random.seed(split_seed)
all_eps = list(range(total_episodes))
random.shuffle(all_eps)
val_episode_indices = sorted(all_eps[train_count:])

if not val_episode_indices:
    print("No validation episodes configured. Skipping.")
    sys.exit(0)

try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi0 import PI0Policy
    from lerobot.policies.factory import make_pre_post_processors
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure lerobot is installed with pip install -e '.[pi,peft]'")
    sys.exit(1)

# Find the latest checkpoint
checkpoint_dirs = sorted(glob.glob(os.path.join(output_dir, "checkpoints", "*")))
if not checkpoint_dirs:
    print(f"No checkpoints found in {output_dir}/checkpoints/")
    print("Skipping validation loss computation.")
    sys.exit(0)

last_checkpoint = checkpoint_dirs[-1]
pretrained_dir = os.path.join(last_checkpoint, "pretrained_model")
if not os.path.isdir(pretrained_dir):
    pretrained_dir = last_checkpoint

print(f"Loading checkpoint from: {pretrained_dir}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load policy
try:
    policy = PI0Policy.from_pretrained(pretrained_dir).to(device).eval()
except Exception as e:
    print(f"Could not load policy: {e}")
    print("You may need to manually evaluate validation loss.")
    sys.exit(0)

# Load validation dataset
print(f"Loading validation dataset ({len(val_episode_indices)} episodes)...")
val_dataset = LeRobotDataset(
    dataset_repo,
    root=dataset_root,
    episodes=val_episode_indices,
)

dataloader = torch.utils.data.DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
)

# Compute validation loss
print("Computing validation loss...")
total_loss = 0.0
num_batches = 0

with torch.no_grad():
    for batch in dataloader:
        # Move batch to device
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        try:
            output = policy.forward(batch)
            if isinstance(output, dict) and "loss" in output:
                total_loss += output["loss"].item()
            elif isinstance(output, torch.Tensor):
                total_loss += output.item()
            else:
                print(f"Unexpected output type: {type(output)}. Trying .loss attribute...")
                total_loss += output.loss.item()
            num_batches += 1
        except Exception as e:
            print(f"Error in batch {num_batches}: {e}")
            # Try to continue with remaining batches
            continue

if num_batches > 0:
    avg_val_loss = total_loss / num_batches
    print(f"\n{'='*45}")
    print(f" Validation Results")
    print(f"{'='*45}")
    print(f" Validation loss:  {avg_val_loss:.6f}")
    print(f" Batches evaluated: {num_batches}")
    print(f" Val episodes:     {len(val_episode_indices)}")
    print(f"{'='*45}")

    # Save results
    results = {
        "val_loss": avg_val_loss,
        "num_batches": num_batches,
        "val_episodes": val_episode_indices,
        "checkpoint": pretrained_dir,
    }
    results_path = os.path.join(output_dir, "val_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f" Results saved to: {results_path}")
else:
    print("WARNING: No batches were successfully evaluated.")
    print("The validation loss computation encountered errors.")
    print("You may need to check the dataset format or policy compatibility.")

VALSCRIPT

echo ""
echo "============================================="
echo " All done!"
echo " Checkpoints: ${OUTPUT_DIR}/checkpoints/"
echo " Val results: ${OUTPUT_DIR}/val_results.json"
echo "============================================="
