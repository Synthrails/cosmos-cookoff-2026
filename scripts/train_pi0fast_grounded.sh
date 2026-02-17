#!/usr/bin/env bash
# Fine-tune pi0fast-base on the grounded grab-things dataset with LoRA.
#
# Prerequisites:
#   1. Run the dataset conversion first:
#      conda run -n env1 python -m scripts.create_grounded_lerobot_dataset
#
#   2. Verify the dataset loaded correctly:
#      conda run -n env1 python -c "
#        import sys; sys.path.insert(0, '/home/synthrails/lerobot/src')
#        from lerobot.datasets.lerobot_dataset import LeRobotDataset
#        ds = LeRobotDataset('grounded-grab-things',
#            root='/home/synthrails/grounded_vla_training/outputs/grounded-grab-things-lerobot')
#        print(len(ds), ds.meta.info)
#      "
#
# Usage:
#   bash scripts/train_pi0fast_grounded.sh

set -eo pipefail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATASET_ROOT="/home/synthrails/grounded_vla_training/outputs/grounded-grab-things-lerobot"
DATASET_REPO="grounded-grab-things"
OUTPUT_DIR="./outputs/pi0fast_grounded_lora"
JOB_NAME="pi0fast_grounded_lora"
PRETRAINED="lerobot/pi0_fast_base"

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE=8
STEPS=10000
LR=1e-4
WARMUP=200

# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
conda run -n env1 \
  python /home/synthrails/lerobot/src/lerobot/scripts/lerobot_train.py \
    --dataset.repo_id="${DATASET_REPO}" \
    --dataset.root="${DATASET_ROOT}" \
    --policy.path="${PRETRAINED}" \
    --policy.dtype=bfloat16 \
    --policy.device=cuda \
    --policy.gradient_checkpointing=true \
    --policy.optimizer_lr="${LR}" \
    --policy.scheduler_warmup_steps="${WARMUP}" \
    --policy.scheduler_decay_steps="${STEPS}" \
    --policy.scheduler_decay_lr=1e-5 \
    --output_dir="${OUTPUT_DIR}" \
    --job_name="${JOB_NAME}" \
    --batch_size="${BATCH_SIZE}" \
    --steps="${STEPS}" \
    --save_freq=2000 \
    --log_freq=50 \
    --wandb.enable=false \
    --peft.method_type=LORA \
    --peft.target_modules='["q_proj","k_proj","v_proj","o_proj"]' \
    --peft.r=16
