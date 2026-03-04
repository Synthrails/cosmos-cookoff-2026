#!/usr/bin/env bash
set -eo pipefail

DATASET_ROOT="${1:?Usage: $0 <dataset-root-dir>}"
OUTPUT_DIR="./outputs/train_pi0_lora"

conda run -n training python -m lerobot.scripts.lerobot_train \
    --policy.type=pi0 \
    --policy.pretrained_path=lerobot/pi0_base \
    --policy.push_to_hub=false \
    --dataset.repo_id=grounded-grab-things \
    --dataset.root="${DATASET_ROOT}" \
    --output_dir="${OUTPUT_DIR}" \
    --batch_size=8 \
    --steps=10000 \
    --save_freq=2000 \
    --log_freq=100 \
    --wandb.enable=false \
    --peft.method_type=LORA \
    --peft.target_modules='["q_proj","k_proj","v_proj","o_proj"]'
