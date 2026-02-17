#!/usr/bin/env bash
set -eo pipefail

DATASET_ROOT="/home/synthrails/grounded_vla_training/outputs/grounded-grab-things-lerobot"
OUTPUT_DIR="./outputs/train_pi0fast_lora"

conda run -n env1 python -m lerobot.scripts.lerobot_train \
    --policy.type=pi0_fast \
    --policy.pretrained_path=lerobot/pi0fast-base \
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
