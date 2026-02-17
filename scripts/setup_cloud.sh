#!/usr/bin/env bash
# Full setup for a Nebius cloud GPU instance with GCS storage.
#
# Prerequisites:
#   - A GCS service account key JSON file uploaded to the VM (or pass via env)
#   - Set WANDB_API_KEY env var for logging
#
# Usage:
#   export WANDB_API_KEY=...
#   bash setup_cloud.sh /path/to/gcs-service-account-key.json
set -eo pipefail

GCS_BUCKET="gs://grounded-vla-training"
GCS_KEY_FILE="${1:-$HOME/gcs-key.json}"
VENV_DIR="$HOME/venv"

echo "=== [1/7] System packages ==="
sudo apt-get update -qq && sudo apt-get install -y -qq python3-venv python3-pip apt-transport-https ca-certificates gnupg curl tmux > /dev/null

# Install gcloud CLI if not present
if ! command -v gcloud &> /dev/null; then
    echo "Installing Google Cloud CLI..."
    curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | sudo gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
    echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" | sudo tee /etc/apt/sources.list.d/google-cloud-sdk.list > /dev/null
    sudo apt-get update -qq && sudo apt-get install -y -qq google-cloud-cli > /dev/null
fi

echo "=== [2/7] Authenticating with GCS ==="
if [ -f "$GCS_KEY_FILE" ]; then
    gcloud auth activate-service-account --key-file="$GCS_KEY_FILE"
else
    echo "No key file at $GCS_KEY_FILE — assuming already authenticated or using attached SA."
fi

echo "=== [3/7] Downloading dataset + code from GCS ==="
mkdir -p ~/data ~/lerobot
gsutil -m cp -r ${GCS_BUCKET}/grounded-grab-things-lerobot/ ~/data/
gsutil cp ${GCS_BUCKET}/lerobot.tar.gz /tmp/lerobot.tar.gz
tar xzf /tmp/lerobot.tar.gz -C ~/lerobot

# Fix double-nested path from gsutil cp -r
# gsutil copies gs://bucket/dir/ -> ~/data/dir/dir/ — flatten it
if [ -d ~/data/grounded-grab-things-lerobot/grounded-grab-things-lerobot/data ]; then
    echo "  Fixing nested directory structure..."
    mv ~/data/grounded-grab-things-lerobot/grounded-grab-things-lerobot/* ~/data/grounded-grab-things-lerobot/
    rmdir ~/data/grounded-grab-things-lerobot/grounded-grab-things-lerobot
fi

echo "=== [4/7] Creating Python virtual environment ==="
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

# Make venv activate automatically in new shells / tmux
echo "source $VENV_DIR/bin/activate" >> ~/.bashrc

echo "=== [5/7] Installing Python packages ==="
pip install -q --upgrade pip
pip install -q "transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi" --force-reinstall --no-deps
pip install -q "tokenizers>=0.21,<0.22"
pip install -q "peft>=0.17.0"
pip install -q wandb
pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -q -e ~/lerobot
pip install -q scipy

echo "=== [6/7] WandB login ==="
if [ -n "$WANDB_API_KEY" ]; then
    wandb login "$WANDB_API_KEY"
else
    echo "WARNING: WANDB_API_KEY not set. Run 'wandb login' manually."
fi

echo "=== [7/7] Verifying installation ==="
python -c "from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly()"
python -c "from lerobot.policies.pi0.modeling_pi0 import PI0Policy; print('PI0 OK')"
python -c "from lerobot.policies.pi0_fast.modeling_pi0_fast import PI0FastPolicy; print('PI0Fast OK')"
python -c "from lerobot.policies.pi05.modeling_pi05 import PI05Policy; print('PI05 OK')"
python -c "from peft import LoraConfig; print('peft OK')"
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')"

echo ""
echo "=== Ready! ==="
echo "Dataset at: ~/data/grounded-grab-things-lerobot"
echo "Venv auto-activates in new shells (including tmux)."
echo ""
echo "Start training in tmux:"
echo "  tmux new -s train 'bash ~/repo/scripts/nebius_train_pi0.sh'"
echo "  tmux new -s train 'bash ~/repo/scripts/nebius_train_pi0fast.sh'"
echo "  tmux new -s train 'bash ~/repo/scripts/nebius_train_pi05.sh'"
echo ""
echo "After disconnect, reattach with:  tmux attach -t train"
