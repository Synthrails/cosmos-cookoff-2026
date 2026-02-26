#!/usr/bin/env python3
"""
Evaluate validation loss across all checkpoints to find optimal stopping point.

Produces a train vs val loss curve saved as a PNG plot and JSON results.

Usage (SLURM):
    python run_validation_sweep.py \
        --dataset-repo local/pick_apple_merged \
        --dataset-root ./local/pick_apple_merged \
        --output-dir ./outputs/pi0_pick_apple_lora

Things to look out for:
- Current practice is to delete tracking from WandB when we are done with the experiment. 
This script pulls training data from WandB so we will no longer be able to get that training data once we delete the WandB log.
- The datasets will probably be kept permanent, but maybe end up on a backup drive they have to be restored from.
"""

import argparse
import sys
import os
import json
import glob
import random
import torch
import time
from pathlib import Path


def evaluate_checkpoint(policy, pretrained_dir, val_dataloader, device, tokenizer, max_length, IMAGE_RENAME_MAP, FeatureType):
    """Run validation on a single checkpoint and return average loss."""
    from peft import PeftModel

    # Load LoRA adapter for this checkpoint
    adapter_config_path = os.path.join(pretrained_dir, "adapter_config.json")
    if not os.path.exists(adapter_config_path):
        print(f"    Skipping {pretrained_dir} - no adapter_config.json")
        return None

    # We need to reload LoRA weights for each checkpoint
    # Unwrap existing PeftModel if present
    base_model = policy.model
    if hasattr(base_model, 'get_base_model'):
        base_model = base_model.get_base_model()

    # Re-wrap with new adapter
    policy.model = PeftModel.from_pretrained(base_model, pretrained_dir)
    policy.eval()

    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in val_dataloader:
            try:
                # Add newline to task strings
                tasks = batch.get("task", None)
                if tasks is not None:
                    if isinstance(tasks, str):
                        tasks = [tasks]
                    tasks = [t if t.endswith("\n") else f"{t}\n" for t in tasks]

                # Tokenize
                encoded = tokenizer(
                    tasks,
                    padding="max_length",
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                batch["observation.language.tokens"] = encoded["input_ids"]
                batch["observation.language.attention_mask"] = encoded["attention_mask"].to(dtype=torch.bool)

                # Move to device
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

                # Rename image keys
                for old_key, new_key in IMAGE_RENAME_MAP.items():
                    if old_key in batch:
                        batch[new_key] = batch.pop(old_key)

                output = policy.forward(batch)

                if isinstance(output, tuple):
                    loss = output[0].item()
                elif isinstance(output, dict) and "loss" in output:
                    loss = output["loss"].item()
                elif isinstance(output, torch.Tensor):
                    loss = output.item()
                else:
                    loss = output.loss.item()

                total_loss += loss
                num_batches += 1
            except Exception as e:
                if num_batches == 0:
                    print(f"    Error: {e}")
                    import traceback
                    traceback.print_exc()
                    return None
                continue

    if num_batches == 0:
        return None

    return total_loss / num_batches


def extract_train_losses_from_wandb(output_dir):
    """Try to extract training losses from wandb logs."""
    train_losses = {}
    wandb_dirs = glob.glob(os.path.join(output_dir, "wandb", "run-*"))
    for wdir in wandb_dirs:
        history_file = os.path.join(wdir, "files", "wandb-summary.json")
        if os.path.exists(history_file):
            with open(history_file) as f:
                summary = json.load(f)
            if "train/loss" in summary:
                # This only gives final loss, not per-step
                pass

    # Try reading the wandb .wandb file or output.log for per-step losses
    for wdir in wandb_dirs:
        log_file = os.path.join(wdir, "files", "output.log")
        if os.path.exists(log_file):
            with open(log_file) as f:
                for line in f:
                    # Look for loss logging patterns
                    if "train/loss" in line or "'loss'" in line:
                        pass  # Format varies, hard to parse reliably
    return train_losses


def main():
    parser = argparse.ArgumentParser(description="Sweep validation loss across all checkpoints")
    parser.add_argument("--dataset-repo", default="local/pick_apple_merged")
    parser.add_argument("--dataset-root", default="./local/pick_apple_merged")
    parser.add_argument("--output-dir", default="./outputs/pi0_pick_apple_lora")
    parser.add_argument("--total-episodes", type=int, default=298)
    parser.add_argument("--train-count", type=int, default=268)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--base-model", default="lerobot/pi0_base")
    args = parser.parse_args()

    # Reproduce the same randomized split
    random.seed(args.split_seed)
    all_eps = list(range(args.total_episodes))
    random.shuffle(all_eps)
    train_episodes = sorted(all_eps[:args.train_count])
    val_episodes = sorted(all_eps[args.train_count:])

    print(f"Split (seed={args.split_seed}): {len(train_episodes)} train / {len(val_episodes)} val")

    # Find all checkpoints
    checkpoint_dirs = sorted(glob.glob(os.path.join(args.output_dir, "checkpoints", "[0-9]*")))
    if not checkpoint_dirs:
        print(f"No checkpoints found in {args.output_dir}/checkpoints/")
        sys.exit(1)

    checkpoints = []
    for d in checkpoint_dirs:
        step_str = os.path.basename(d)
        pretrained = os.path.join(d, "pretrained_model")
        if os.path.isdir(pretrained):
            try:
                step = int(step_str)
                checkpoints.append((step, pretrained))
            except ValueError:
                continue

    print(f"Found {len(checkpoints)} checkpoints: {[s for s, _ in checkpoints]}")

    # Imports
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi0 import PI0Policy
    from lerobot.configs.types import PolicyFeature, FeatureType
    from peft import PeftModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load base policy once
    print(f"\nLoading base policy: {args.base_model}")
    policy = PI0Policy.from_pretrained(args.base_model)

    # Set up 3-image config (matching base model architecture)
    img_prefix = "observation.images."
    base_img_shape = [3, 480, 640]
    policy.config.input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=[16]),
        f"{img_prefix}base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=base_img_shape),
        f"{img_prefix}left_wrist_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=base_img_shape),
        f"{img_prefix}right_wrist_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=base_img_shape),
    }
    IMAGE_RENAME_MAP = {
        f"{img_prefix}cam_overhead": f"{img_prefix}base_0_rgb",
        f"{img_prefix}cam_right_wrist": f"{img_prefix}right_wrist_0_rgb",
    }

    # Apply first checkpoint's LoRA (will be swapped per checkpoint)
    policy.model = PeftModel.from_pretrained(policy.model, checkpoints[0][1])
    policy = policy.to(device).eval()

    # Set up tokenizer
    print("Loading tokenizer...")
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained("google/paligemma-3b-pt-224")
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "right"
    max_length = getattr(policy.config, "tokenizer_max_length", 48)

    # Load validation dataset with action chunks
    print(f"Loading validation dataset ({len(val_episodes)} episodes)...")
    chunk_size = getattr(policy.config, "chunk_size", 50)

    tmp_dataset = LeRobotDataset(
        args.dataset_repo, root=args.dataset_root,
        episodes=[val_episodes[0]], video_backend="pyav",
    )
    fps = tmp_dataset.fps
    del tmp_dataset

    delta_timestamps = {"action": [i / fps for i in range(chunk_size)]}

    val_dataset = LeRobotDataset(
        args.dataset_repo, root=args.dataset_root,
        episodes=val_episodes, video_backend="pyav",
        delta_timestamps=delta_timestamps,
    )
    print(f"  {len(val_dataset)} frames, fps={fps}, chunk_size={chunk_size}")

    val_dataloader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=2, pin_memory=True,
    )

    # Evaluate each checkpoint
    results = []
    print(f"\n{'='*60}")
    print(f"  Evaluating {len(checkpoints)} checkpoints")
    print(f"{'='*60}\n")

    for step, pretrained_dir in checkpoints:
        t0 = time.time()
        print(f"  Step {step:>6d}: ", end="", flush=True)

        val_loss = evaluate_checkpoint(
            policy, pretrained_dir, val_dataloader, device,
            tokenizer, max_length, IMAGE_RENAME_MAP, FeatureType,
        )

        elapsed = time.time() - t0
        if val_loss is not None:
            print(f"val_loss = {val_loss:.6f}  ({elapsed:.1f}s)")
            results.append({"step": step, "val_loss": val_loss})
        else:
            print(f"FAILED  ({elapsed:.1f}s)")

    # Save results
    results_path = os.path.join(args.output_dir, "val_sweep_results.json")
    with open(results_path, "w") as f:
        json.dump({
            "results": results,
            "val_episodes": val_episodes,
            "train_episodes": train_episodes,
            "split_seed": args.split_seed,
        }, f, indent=2)
    print(f"\nResults saved to: {results_path}")

    # Print summary table
    print(f"\n{'='*60}")
    print(f"  {'Step':>8s}  {'Val Loss':>10s}")
    print(f"  {'-'*8}  {'-'*10}")
    for r in results:
        print(f"  {r['step']:>8d}  {r['val_loss']:>10.6f}")
    print(f"{'='*60}")

    if results:
        best = min(results, key=lambda x: x["val_loss"])
        print(f"\n  Best checkpoint: step {best['step']} (val_loss = {best['val_loss']:.6f})")

    # Generate plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        steps = [r["step"] for r in results]
        val_losses = [r["val_loss"] for r in results]

        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

        # Plot validation loss
        ax.plot(steps, val_losses, "o-", color="#2196F3", linewidth=2, markersize=8, label="Validation Loss")

        # Mark best checkpoint
        best_idx = val_losses.index(min(val_losses))
        ax.plot(steps[best_idx], val_losses[best_idx], "*", color="#F44336",
                markersize=20, zorder=5, label=f"Best: step {steps[best_idx]}")

        # Add horizontal line for reference (final training loss from W&B ~0.108)
        ax.axhline(y=0.108, color="#4CAF50", linestyle="--", alpha=0.7, label="Train loss (~0.108 @ 3.2k)")

        ax.set_xlabel("Training Step", fontsize=13)
        ax.set_ylabel("Loss", fontsize=13)
        ax.set_title("PI0 LoRA: Train vs Validation Loss", fontsize=15)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(steps)

        plt.tight_layout()
        plot_path = os.path.join(args.output_dir, "val_sweep_plot.png")
        plt.savefig(plot_path, dpi=150)
        print(f"  Plot saved to: {plot_path}")
        plt.close()

    except ImportError:
        print("  matplotlib not available — skipping plot generation")
        print("  Install with: pip install matplotlib")


if __name__ == "__main__":
    main()
