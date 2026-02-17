"""
Training script for grounded VLA (Pi-0 with LoRA + flow matching).

Features:
- Weights & Biases logging (loss, lr, grad norm, example images)
- Checkpointing every N steps
- Gradient accumulation
- Mixed precision bf16
- NaN loss handling (skip batch, log warning)
- Cosine LR schedule with warmup
- Multi-GPU support (DDP)
- Config-driven (YAML)

Usage:
    python -m training.train \
        --config config/training.yaml \
        --dataset_dir /path/to/lerobot/dataset \
        --preprocessed_dir /path/to/preprocessed
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import yaml

from utils.device import get_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load training configuration from YAML."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def setup_distributed() -> tuple[int, int, bool]:
    """Set up distributed training if available.

    Returns:
        (local_rank, world_size, is_distributed)
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])

        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)

        logger.info(
            "Distributed training: rank=%d, local_rank=%d, world_size=%d",
            rank, local_rank, world_size,
        )
        return local_rank, world_size, True

    return 0, 1, False


def cleanup_distributed() -> None:
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """Check if this is the main process (rank 0)."""
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Create cosine learning rate schedule with linear warmup.

    Args:
        optimizer: The optimizer.
        warmup_steps: Number of warmup steps.
        total_steps: Total training steps.
        min_lr_ratio: Minimum LR as fraction of peak LR.

    Returns:
        LambdaLR scheduler.
    """
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_gradient_norm(model: nn.Module) -> float:
    """Compute the L2 norm of all gradients."""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return total_norm ** 0.5


def print_training_summary(
    config: dict,
    dataset_stats: dict,
    param_counts: dict,
    memory_est: dict,
) -> None:
    """Print a comprehensive training summary at startup."""
    sep = "=" * 60
    print(f"\n{sep}")
    print("  GROUNDED VLA TRAINING SUMMARY")
    print(sep)

    print("\n  Dataset:")
    for k, v in dataset_stats.items():
        print(f"    {k}: {v}")

    print("\n  Model:")
    print(f"    checkpoint: {config['model']['checkpoint']}")
    print(f"    total_params: {param_counts['total_params']:,}")
    print(f"    trainable_params: {param_counts['trainable_params']:,}")
    print(f"    frozen_params: {param_counts['frozen_params']:,}")
    print(f"    trainable_ratio: {100 * param_counts['trainable_params'] / max(1, param_counts['total_params']):.2f}%")
    print(f"    lora_rank: {config['model']['lora_rank']}")

    print("\n  Training:")
    tc = config["training"]
    print(f"    learning_rate: {tc['learning_rate']}")
    print(f"    batch_size: {tc['batch_size']}")
    print(f"    max_steps: {tc['max_steps']}")
    print(f"    warmup_steps: {tc['warmup_steps']}")
    print(f"    mixed_precision: {tc['mixed_precision']}")
    print(f"    gradient_clip: {tc['gradient_clip_max_norm']}")

    print("\n  Memory Estimate:")
    for k, v in memory_est.items():
        print(f"    {k}: {v:.2f} GB")

    avail = torch.cuda.get_device_properties(0).total_mem / 1e9 if torch.cuda.is_available() else 0
    print(f"    gpu_available: {avail:.1f} GB")
    print(f"    gpu_name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")

    print(f"\n{sep}\n")


def train(
    config_path: str,
    dataset_dir: str,
    preprocessed_dir: str,
) -> None:
    """Main training function.

    Args:
        config_path: Path to training.yaml.
        dataset_dir: Path to LeRobot dataset.
        preprocessed_dir: Path to preprocessed grounded observations.
    """
    config = load_config(config_path)

    # Distributed setup
    local_rank, world_size, is_distributed = setup_distributed()
    if is_distributed:
        device = f"cuda:{local_rank}"
    else:
        device = get_device()

    # Set seed
    seed = config["training"].get("seed", 42)
    torch.manual_seed(seed + local_rank)

    # ---- Dataset ----
    from training.dataset import GroundedVLADataset, grounded_vla_collate_fn

    dataset = GroundedVLADataset(
        preprocessed_dir=preprocessed_dir,
        dataset_dir=dataset_dir,
        action_chunk_size=config["data"]["action_chunk_size"],
        cameras=config["data"].get("cameras"),
    )
    dataset_stats = dataset.get_stats()

    sampler = DistributedSampler(dataset, shuffle=True) if is_distributed else None
    dataloader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"] // world_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=config["data"]["num_workers"],
        pin_memory=config["data"]["pin_memory"],
        collate_fn=grounded_vla_collate_fn,
        drop_last=True,
        persistent_workers=config["data"]["num_workers"] > 0,
    )

    # ---- Model ----
    from training.model import PolicyWithLoRA, estimate_memory_usage

    model = PolicyWithLoRA(
        checkpoint=config["model"]["checkpoint"],
        policy_type=config["model"].get("policy_type", "pi0"),
        lora_rank=config["model"]["lora_rank"],
        lora_alpha=config["model"]["lora_alpha"],
        lora_target_modules=config["model"]["lora_target_modules"],
        lora_dropout=config["model"].get("lora_dropout", 0.0),
        device=device,
        dtype=config["training"]["mixed_precision"],
    )

    param_counts = model.get_param_counts()
    memory_est = estimate_memory_usage(
        param_counts["total_params"],
        param_counts["trainable_params"],
        config["training"]["batch_size"] // world_size,
        config["training"]["mixed_precision"],
    )

    if is_main_process():
        print_training_summary(config, dataset_stats, param_counts, memory_est)

    # Wrap with DDP if distributed
    if is_distributed:
        model = model.to(device)
        ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
    else:
        ddp_model = model

    # ---- Optimizer ----
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )

    # ---- Scheduler ----
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        warmup_steps=config["training"]["warmup_steps"],
        total_steps=config["training"]["max_steps"],
    )

    # ---- Mixed precision ----
    use_amp = config["training"]["mixed_precision"] == "bf16" and torch.cuda.is_available()
    scaler = None  # bf16 doesn't need GradScaler
    autocast_dtype = torch.bfloat16 if use_amp else torch.float32

    # ---- W&B ----
    if is_main_process():
        import wandb
        wandb_cfg = config["logging"]
        run_name = wandb_cfg.get("wandb_run_name") or f"grounded-vla-lr{config['training']['learning_rate']}"
        wandb.init(
            project=wandb_cfg["wandb_project"],
            name=run_name,
            config={
                **config,
                "dataset_stats": dataset_stats,
                "param_counts": param_counts,
            },
        )

    # ---- Paths ----
    paths = config.get("paths", {})
    checkpoint_dir = paths.get("checkpoint_dir", "./checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # ---- Training loop ----
    model.train()
    grad_accum_steps = config["training"].get("gradient_accumulation_steps", 1)
    max_steps = config["training"]["max_steps"]
    log_every = config["logging"]["log_every"]
    image_log_every = config["logging"]["image_log_every"]
    checkpoint_every = config["logging"]["checkpoint_every"]
    grad_clip = config["training"]["gradient_clip_max_norm"]

    global_step = 0
    examples_processed = 0
    nan_count = 0
    running_loss = 0.0
    t_start = time.time()

    logger.info("Starting training for %d steps ...", max_steps)

    while global_step < max_steps:
        if is_distributed:
            sampler.set_epoch(global_step // len(dataloader))

        for batch in dataloader:
            if global_step >= max_steps:
                break

            # Move batch to device
            batch_device = {
                "observation": batch["observation"].to(device, dtype=autocast_dtype),
                "action_chunk": batch["action_chunk"].to(device, dtype=autocast_dtype),
                "action_mask": batch["action_mask"].to(device),
                "state": batch["state"].to(device, dtype=autocast_dtype),
                "instruction": batch["instruction"],
            }

            # Forward pass with autocast
            with torch.amp.autocast("cuda", dtype=autocast_dtype, enabled=use_amp):
                outputs = ddp_model(batch_device)
                loss = outputs["loss"]
                loss = loss / grad_accum_steps

            # Check for NaN loss
            if torch.isnan(loss) or torch.isinf(loss):
                nan_count += 1
                logger.warning(
                    "Step %d: NaN/inf loss detected (count: %d), skipping batch",
                    global_step, nan_count,
                )
                optimizer.zero_grad()
                if is_main_process():
                    import wandb
                    wandb.log({"nan_loss_count": nan_count}, step=global_step)
                continue

            # Backward
            loss.backward()

            # Gradient accumulation
            if (global_step + 1) % grad_accum_steps == 0:
                # Gradient clipping
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), grad_clip,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            else:
                grad_norm = compute_gradient_norm(model)

            # Track metrics
            batch_size = batch["observation"].shape[0]
            examples_processed += batch_size * world_size
            running_loss += loss.item() * grad_accum_steps

            # Logging
            if global_step % log_every == 0 and is_main_process():
                avg_loss = running_loss / max(1, log_every)
                lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - t_start
                steps_per_sec = (global_step + 1) / max(1, elapsed)
                eta_sec = (max_steps - global_step) / max(0.001, steps_per_sec)

                logger.info(
                    "step=%d loss=%.4f lr=%.2e grad_norm=%.2f "
                    "examples=%d speed=%.1f steps/s eta=%.0fm",
                    global_step, avg_loss, lr, grad_norm,
                    examples_processed, steps_per_sec, eta_sec / 60,
                )

                import wandb
                wandb.log({
                    "train/loss": avg_loss,
                    "train/learning_rate": lr,
                    "train/gradient_norm": grad_norm,
                    "train/step": global_step,
                    "train/examples_processed": examples_processed,
                    "train/steps_per_second": steps_per_sec,
                }, step=global_step)

                running_loss = 0.0

            # Image logging
            if global_step % image_log_every == 0 and global_step > 0 and is_main_process():
                _log_example_images(batch, global_step)

            # Checkpointing
            if global_step % checkpoint_every == 0 and global_step > 0 and is_main_process():
                ckpt_path = os.path.join(checkpoint_dir, f"step_{global_step:06d}")
                os.makedirs(ckpt_path, exist_ok=True)

                # Save LoRA weights
                base_model = model.policy.model if not is_distributed else model.module.policy.model
                base_model.save_pretrained(ckpt_path)

                # Save optimizer and scheduler state
                torch.save({
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "global_step": global_step,
                    "examples_processed": examples_processed,
                    "nan_count": nan_count,
                }, os.path.join(ckpt_path, "training_state.pt"))

                logger.info("Checkpoint saved: %s", ckpt_path)

            global_step += 1

    # Final save
    if is_main_process():
        final_path = os.path.join(checkpoint_dir, "final")
        os.makedirs(final_path, exist_ok=True)
        base_model = model.policy.model if not is_distributed else model.module.policy.model
        base_model.save_pretrained(final_path)
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "global_step": global_step,
            "examples_processed": examples_processed,
            "nan_count": nan_count,
        }, os.path.join(final_path, "training_state.pt"))

        logger.info("Training complete. Final model saved to %s", final_path)
        logger.info(
            "Total: %d steps, %d examples, %d NaN batches skipped",
            global_step, examples_processed, nan_count,
        )

        import wandb
        wandb.finish()

    cleanup_distributed()


def _log_example_images(batch: dict, step: int) -> None:
    """Log sample grounded observations to wandb."""
    import wandb

    images = []
    n_samples = min(4, batch["observation"].shape[0])

    for i in range(n_samples):
        # observation is [3, H, W] float in [0, 1]
        img_tensor = batch["observation"][i].cpu()
        # Convert to [H, W, 3] uint8
        img_np = (img_tensor.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype("uint8")
        caption = batch["instruction"][i] if i < len(batch["instruction"]) else ""
        images.append(wandb.Image(img_np, caption=f"[{i}] {caption}"))

    wandb.log({"train/example_observations": images}, step=step)


def main():
    parser = argparse.ArgumentParser(
        description="Train grounded VLA (Pi-0 with LoRA)",
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to training.yaml",
    )
    parser.add_argument(
        "--dataset_dir", type=str, required=True,
        help="Path to original LeRobot dataset",
    )
    parser.add_argument(
        "--preprocessed_dir", type=str, required=True,
        help="Path to preprocessed grounded observations",
    )
    args = parser.parse_args()

    train(
        config_path=args.config,
        dataset_dir=args.dataset_dir,
        preprocessed_dir=args.preprocessed_dir,
    )


if __name__ == "__main__":
    main()
