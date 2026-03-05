#!/usr/bin/env bash
# Full setup for a cloud GPU instance with GCS storage.
#
# Prerequisites:
#   - A GCS service account key JSON file uploaded to the VM (or pass via env)
#   - Set WANDB_API_KEY env var for logging (optional)
#   - Set HF_TOKEN env var for downloading models from HuggingFace (e.g. pi0_base)
#   - Upload your dataset to GCS beforehand (see README Step 4)
#
# Usage:
#   export WANDB_API_KEY=...
#   export HF_TOKEN=...
#   bash setup_cloud.sh /path/to/gcs-service-account-key.json [dataset-name]
#
# Example:
#   bash setup_cloud.sh ~/gcs-key.json grounded-pick-apple-merged
set -eo pipefail

GCS_BUCKET="${GCS_BUCKET:-gs://your-gcs-bucket}"
GCS_KEY_FILE="${1:-$HOME/gcs-key.json}"
DATASET_NAME="${2:-}"
VENV_DIR="$HOME/venv"

echo "=== [1/6] System packages ==="
sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv python3-pip apt-transport-https ca-certificates gnupg curl tmux > /dev/null

# Install gcloud CLI if not present
if ! command -v gcloud &> /dev/null; then
    echo "Installing Google Cloud CLI..."
    curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
    echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" | sudo tee /etc/apt/sources.list.d/google-cloud-sdk.list > /dev/null
    sudo apt-get update -qq && sudo apt-get install -y -qq google-cloud-cli > /dev/null
fi

echo "=== [2/6] Authenticating with GCS ==="
if [ -f "$GCS_KEY_FILE" ]; then
    gcloud auth activate-service-account --key-file="$GCS_KEY_FILE"
else
    echo "No key file at $GCS_KEY_FILE — assuming already authenticated or using attached SA."
fi

echo "=== [3/6] Downloading dataset from GCS ==="
if [ -n "$DATASET_NAME" ]; then
    mkdir -p ~/data
    gsutil -m cp -r "${GCS_BUCKET}/${DATASET_NAME}/" ~/data/

    # Fix double-nested path from gsutil cp -r
    # gsutil copies gs://bucket/dir/ -> ~/data/dir/dir/ — flatten it
    if [ -d "$HOME/data/${DATASET_NAME}/${DATASET_NAME}/data" ]; then
        echo "  Fixing nested directory structure..."
        mv "$HOME/data/${DATASET_NAME}/${DATASET_NAME}/"* "$HOME/data/${DATASET_NAME}/"
        rmdir "$HOME/data/${DATASET_NAME}/${DATASET_NAME}"
    fi
    echo "  Dataset at: ~/data/${DATASET_NAME}"
else
    echo "  No dataset name provided — skipping download."
    echo "  You can download manually: gsutil -m cp -r ${GCS_BUCKET}/<dataset-name>/ ~/data/"
fi

echo "=== [4/6] Creating Python virtual environment ==="
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

# Make venv activate automatically in new shells / tmux
grep -qxF "source $VENV_DIR/bin/activate" ~/.bashrc || echo "source $VENV_DIR/bin/activate" >> ~/.bashrc

echo "=== [5/6] Installing Python packages ==="
pip install -q --upgrade pip
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -q "transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi" --force-reinstall --no-deps
pip install -q "tokenizers>=0.21,<0.22"
pip install -q "peft>=0.17.0"
pip install -q "lerobot @ git+https://github.com/huggingface/lerobot.git"
pip install -q wandb scipy

echo "=== [6/7] HuggingFace login ==="
if [ -n "$HF_TOKEN" ]; then
    huggingface-cli login --token "$HF_TOKEN"
else
    echo "WARNING: HF_TOKEN not set. Run 'huggingface-cli login' manually."
    echo "  Required to download gated models (e.g. lerobot/pi0_base)."
fi

echo "=== [7/7] WandB login ==="
if [ -n "$WANDB_API_KEY" ]; then
    wandb login "$WANDB_API_KEY"
else
    echo "WARNING: WANDB_API_KEY not set. Run 'wandb login' manually."
fi

echo ""
echo "=== Verifying installation ==="
python -c "from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly()"
python -c "from lerobot.policies.pi0.modeling_pi0 import PI0Policy; print('PI0 OK')"
python -c "from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy; print('PI0Fast OK')"
python -c "from lerobot.policies.pi05.modeling_pi05 import PI05Policy; print('PI05 OK')"
python -c "from peft import LoraConfig; print('peft OK')"
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')"

echo ""
echo "=== Ready! ==="
if [ -n "$DATASET_NAME" ]; then
    echo "Dataset at: ~/data/${DATASET_NAME}"
fi
echo "Venv auto-activates in new shells (including tmux)."
echo ""
echo "NOTE: Environment variables (WANDB_API_KEY, HF_TOKEN) do NOT carry"
echo "into tmux sessions. Log in inside tmux before training:"
echo ""
echo "  tmux new -s train"
echo "  wandb login           # if not already logged in"
echo "  huggingface-cli login  # if not already logged in"
echo "  bash train_pi0.sh ~/data/${DATASET_NAME:-my-dataset}"
echo ""
echo "After disconnect, reattach with:  tmux attach -t train"
