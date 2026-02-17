#!/usr/bin/env bash
# Unified training script for grounded VLA with model selection.
#
# Supported models:
#   pi0     - Pi-0 (~3.3B params, LoRA on all linear layers)
#   pi0fast - Pi-0 Fast (lighter variant, LoRA on attention only)
#   pi0_5   - Pi-0.5 (latest iteration)
#
# Usage:
#   bash scripts/train_grounded.sh <model> --dataset_dir <path> --preprocessed_dir <path>
#
# Examples:
#   bash scripts/train_grounded.sh pi0 \
#       --dataset_dir /path/to/lerobot/dataset \
#       --preprocessed_dir /path/to/preprocessed
#
#   bash scripts/train_grounded.sh pi0fast \
#       --dataset_dir /path/to/lerobot/dataset \
#       --preprocessed_dir /path/to/preprocessed
#
#   bash scripts/train_grounded.sh pi0_5 \
#       --dataset_dir /path/to/lerobot/dataset \
#       --preprocessed_dir /path/to/preprocessed
#
# Multi-GPU:
#   NGPUS=2 bash scripts/train_grounded.sh pi0 \
#       --dataset_dir /path/to/dataset \
#       --preprocessed_dir /path/to/preprocessed

set -eo pipefail

# ---------------------------------------------------------------------------
# Parse model argument
# ---------------------------------------------------------------------------
MODEL="${1:?Usage: $0 <pi0|pi0fast|pi0_5> --dataset_dir <path> --preprocessed_dir <path>}"
shift  # remaining args are passed to train.py

case "$MODEL" in
    pi0)     CONFIG="config/training_pi0.yaml" ;;
    pi0fast) CONFIG="config/training_pi0fast.yaml" ;;
    pi0_5)   CONFIG="config/training_pi0_5.yaml" ;;
    *)
        echo "Error: Unknown model '$MODEL'"
        echo "Choose from: pi0, pi0fast, pi0_5"
        exit 1
        ;;
esac

echo "============================================"
echo "  Training model: $MODEL"
echo "  Config: $CONFIG"
echo "============================================"

# ---------------------------------------------------------------------------
# Launch training
# ---------------------------------------------------------------------------
NGPUS="${NGPUS:-1}"

if [ "$NGPUS" -gt 1 ]; then
    echo "  Multi-GPU: $NGPUS GPUs (torchrun)"
    conda run -n env1 \
        torchrun --nproc_per_node "$NGPUS" \
        -m training.train \
        --config "$CONFIG" \
        "$@"
else
    conda run -n env1 \
        python -m training.train \
        --config "$CONFIG" \
        "$@"
fi
