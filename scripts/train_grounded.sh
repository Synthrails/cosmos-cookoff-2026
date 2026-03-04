#!/usr/bin/env bash
# Unified training script for grounded VLA with model selection.
#
# Supported models:
#   pi0 - Pi-0 (~3.3B params, LoRA on all linear layers)
#
# Usage:
#   bash scripts/train_grounded.sh pi0 --dataset_dir <path> --preprocessed_dir <path>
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
    pi0) CONFIG="config/training_pi0.yaml" ;;
    *)
        echo "Error: Unknown model '$MODEL'"
        echo "Choose from: pi0"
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
    conda run -n training \
        torchrun --nproc_per_node "$NGPUS" \
        -m training.train \
        --config "$CONFIG" \
        "$@"
else
    conda run -n training \
        python -m training.train \
        --config "$CONFIG" \
        "$@"
fi
