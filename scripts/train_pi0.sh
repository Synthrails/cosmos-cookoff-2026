#!/usr/bin/env bash
# Train Pi-0 with LoRA on a grounded LeRobot dataset.
#
# Usage:
#   bash scripts/train_pi0.sh <dataset-dir>
#
# Example:
#   bash scripts/train_pi0.sh ~/data/local/my-grounded-dataset
#
# LeRobot requires repo_id in "owner/name" format for local datasets.
# This script derives repo_id from the last two path components:
#   ~/data/local/my-dataset -> repo_id = local/my-dataset
#
# This means the dataset must be inside a subfolder (e.g. local/) under
# some parent directory. If your dataset is at ~/data/my-dataset, move it:
#   mkdir -p ~/data/local && mv ~/data/my-dataset ~/data/local/
set -eo pipefail

DATASET_DIR="${1:?Usage: $0 <dataset-dir>}"

# Resolve to absolute path
DATASET_DIR="$(cd "$DATASET_DIR" && pwd)"

# Derive repo_id from last two path components
# e.g. ~/data/local/my-dataset -> local/my-dataset
DATASET_NAME="$(basename "$DATASET_DIR")"
PARENT_NAME="$(basename "$(dirname "$DATASET_DIR")")"
REPO_ID="${PARENT_NAME}/${DATASET_NAME}"

echo "Dataset: ${DATASET_DIR}"
echo "  root:    ${DATASET_DIR}"
echo "  repo_id: ${REPO_ID}"

OUTPUT_DIR="./outputs/train_pi0_lora"

python -m lerobot.scripts.lerobot_train \
    --policy.type=pi0 \
    --policy.pretrained_path=lerobot/pi0_base \
    --policy.push_to_hub=false \
    --dataset.repo_id="${REPO_ID}" \
    --dataset.root="${DATASET_DIR}" \
    --output_dir="${OUTPUT_DIR}" \
    --batch_size=8 \
    --steps=20000 \
    --save_freq=2000 \
    --log_freq=100 \
    --wandb.enable=true \
    --peft.method_type=LORA \
    --peft.target_modules='["q_proj","k_proj","v_proj","o_proj"]' \
    #--resume=true \
    #--config_path="./outputs/train_pi0_lora/checkpoints/last/pretrained_model/train_config.json"
