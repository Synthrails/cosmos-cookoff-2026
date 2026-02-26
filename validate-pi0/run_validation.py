#!/usr/bin/env python3
"""
Compute validation loss on held-out episodes for a trained Pi0 LoRA checkpoint.

Uses PI0's own TokenizerProcessorStep for correct language tokenization.

Usage:
    python run_validation.py \
        --dataset-repo local/pick_apple_merged \
        --dataset-root ./local/pick_apple_merged \
        --output-dir ./outputs/pi0_pick_apple_lora \
        --total-episodes 298 \
        --train-count 268 \
        --split-seed 42
"""

import argparse
import sys
import os
import json
import glob
import random
import torch
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Compute validation loss on held-out episodes")
    parser.add_argument("--dataset-repo", default="local/pick_apple_merged")
    parser.add_argument("--dataset-root", default="./local/pick_apple_merged")
    parser.add_argument("--output-dir", default="./outputs/pi0_pick_apple_lora")
    parser.add_argument("--total-episodes", type=int, default=298)
    parser.add_argument("--train-count", type=int, default=268)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--base-model", default="lerobot/pi0_base",
                        help="Base pretrained model (used for LoRA checkpoints)")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to specific checkpoint. If not set, uses the latest.")
    args = parser.parse_args()

    # Reproduce the same randomized split
    random.seed(args.split_seed)
    all_eps = list(range(args.total_episodes))
    random.shuffle(all_eps)
    train_episodes = sorted(all_eps[:args.train_count])
    val_episodes = sorted(all_eps[args.train_count:])

    print(f"Split (seed={args.split_seed}):")
    print(f"  Train: {len(train_episodes)} episodes")
    print(f"  Val:   {len(val_episodes)} episodes")
    print(f"  Val indices: {val_episodes}")

    if not val_episodes:
        print("No validation episodes. Exiting.")
        sys.exit(0)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.pi0 import PI0Policy
    from lerobot.configs.types import PolicyFeature, FeatureType

    try:
        from peft import PeftModel
    except ImportError:
        PeftModel = None

    # Find checkpoint
    if args.checkpoint:
        pretrained_dir = args.checkpoint
    else:
        checkpoint_dirs = sorted(glob.glob(os.path.join(args.output_dir, "checkpoints", "*")))
        if not checkpoint_dirs:
            print(f"No checkpoints found in {args.output_dir}/checkpoints/")
            sys.exit(1)
        last_checkpoint = checkpoint_dirs[-1]
        pretrained_dir = os.path.join(last_checkpoint, "pretrained_model")
        if not os.path.isdir(pretrained_dir):
            pretrained_dir = last_checkpoint

    print(f"\nCheckpoint: {pretrained_dir}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Check if this is a LoRA checkpoint
    adapter_config_path = os.path.join(pretrained_dir, "adapter_config.json")
    is_lora = os.path.exists(adapter_config_path)

    if is_lora:
        print("Detected LoRA checkpoint")

        with open(adapter_config_path) as f:
            adapter_cfg = json.load(f)
        base_model_name = adapter_cfg.get("base_model_name_or_path", args.base_model)
        print(f"  Base model: {base_model_name}")

        # Load base policy (correct weights + preprocessor)
        print("  Loading base policy via from_pretrained...")
        policy = PI0Policy.from_pretrained(base_model_name)

        # Patch config with checkpoint's feature mappings (our dataset's camera names)
        checkpoint_config_path = os.path.join(pretrained_dir, "config.json")
        with open(checkpoint_config_path) as f:
            ckpt_cfg = json.load(f)

        # We need the config to list 3 image features (matching base model architecture)
        # but map our 2 dataset cameras to 2 of the 3 slots. The 3rd will be zero-padded
        # by _preprocess_images (line 1210 - pads missing cameras with -1).
        #
        # Base model expects: base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb
        # Our dataset has:    cam_overhead, cam_right_wrist
        # Mapping: cam_overhead -> base_0_rgb, cam_right_wrist -> right_wrist_0_rgb
        #          left_wrist_0_rgb -> missing (will be zero-padded)
        img_prefix = "observation.images."
        base_img_shape = [3, 480, 640]  # our dataset's image shape
        policy.config.input_features = {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=[16]),
            f"{img_prefix}base_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=base_img_shape),
            f"{img_prefix}left_wrist_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=base_img_shape),
            f"{img_prefix}right_wrist_0_rgb": PolicyFeature(type=FeatureType.VISUAL, shape=base_img_shape),
        }
        # We'll rename batch keys before forward to match:
        IMAGE_RENAME_MAP = {
            f"{img_prefix}cam_overhead": f"{img_prefix}base_0_rgb",
            f"{img_prefix}cam_right_wrist": f"{img_prefix}right_wrist_0_rgb",
        }
        print(f"  Config image features: {[k for k,v in policy.config.input_features.items() if v.type == FeatureType.VISUAL]}")
        print(f"  Image rename map: {IMAGE_RENAME_MAP}")

        # Apply LoRA adapter
        if PeftModel is None:
            print("ERROR: peft not installed. Run: pip install peft --no-deps")
            sys.exit(1)
        policy.model = PeftModel.from_pretrained(policy.model, pretrained_dir)
        print("  LoRA adapter applied")

        policy = policy.to(device).eval()
    else:
        policy = PI0Policy.from_pretrained(pretrained_dir).to(device).eval()
        IMAGE_RENAME_MAP = {}
        is_lora = False

    # ---- Set up tokenizer ----
    # Use PaliGemma's processor directly (same as TokenizerProcessorStep uses internally)
    print("Setting up tokenizer...")
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained("google/paligemma-3b-pt-224")
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "right"
    max_length = getattr(policy.config, "tokenizer_max_length", 48)
    print(f"  Tokenizer ready (max_length={max_length})")

    # ---- Load validation dataset ----
    # PI0 expects action chunks of chunk_size=50 timesteps
    chunk_size = getattr(policy.config, "chunk_size", 50)
    # delta_timestamps tells the dataset to load a window of future actions
    # Each value is a frame offset (at dataset fps) from the current timestep
    # We need to figure out the fps to convert frame indices to seconds
    # LeRobot delta_timestamps are in seconds, so we need: [0/fps, 1/fps, ..., 49/fps]
    print(f"\nLoading validation dataset ({len(val_episodes)} episodes)...")
    
    # First load without delta_timestamps to check fps
    tmp_dataset = LeRobotDataset(
        args.dataset_repo,
        root=args.dataset_root,
        episodes=[val_episodes[0]],
        video_backend="pyav",
    )
    fps = tmp_dataset.fps
    print(f"  Dataset FPS: {fps}")
    del tmp_dataset
    
    # Now load with proper delta_timestamps for action chunking
    delta_timestamps = {
        "action": [i / fps for i in range(chunk_size)],
    }
    print(f"  Action chunk_size: {chunk_size}, delta_timestamps range: [0, {(chunk_size-1)/fps:.3f}]s")
    
    val_dataset = LeRobotDataset(
        args.dataset_repo,
        root=args.dataset_root,
        episodes=val_episodes,
        video_backend="pyav",
        delta_timestamps=delta_timestamps,
    )
    print(f"  {len(val_dataset)} frames total")

    dataloader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # ---- Compute validation loss ----
    print(f"\nComputing validation loss...")
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            try:
                # 1. Add newline to task strings (as PI0 processor does)
                tasks = batch.get("task", None)
                if tasks is not None:
                    if isinstance(tasks, str):
                        tasks = [tasks]
                    tasks = [t if t.endswith("\n") else f"{t}\n" for t in tasks]
                    batch["task"] = tasks

                # 2. Tokenize task strings directly
                encoded = tokenizer(
                    tasks,
                    padding="max_length",
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                batch["observation.language.tokens"] = encoded["input_ids"]
                batch["observation.language.attention_mask"] = encoded["attention_mask"].to(dtype=torch.bool)

                # 3. Move tensors to device
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

                # 4. Rename image keys to match base model's expected names
                #    _preprocess_images will zero-pad the missing 3rd image (left_wrist_0_rgb)
                if is_lora:
                    for old_key, new_key in IMAGE_RENAME_MAP.items():
                        if old_key in batch:
                            batch[new_key] = batch.pop(old_key)

                # 5. Forward pass
                if num_batches == 0:
                    # Debug: manually call _preprocess_images and check shapes
                    dbg_images, dbg_img_masks = policy._preprocess_images(batch)
                    print(f"  DEBUG: num_images={len(dbg_images)}")
                    for i, (img, mask) in enumerate(zip(dbg_images, dbg_img_masks)):
                        print(f"    image[{i}]: {img.shape}, mask={mask.shape}, mask_sum={mask.sum()}")
                    lang_t = batch["observation.language.tokens"]
                    lang_m = batch["observation.language.attention_mask"]
                    print(f"    lang_tokens: {lang_t.shape}, dtype={lang_t.dtype}")
                    print(f"    lang_masks: {lang_m.shape}, dtype={lang_m.dtype}")
                    # Check what embed_image returns
                    base_model = policy.model.get_base_model() if hasattr(policy.model, 'get_base_model') else policy.model
                    with torch.no_grad():
                        img_emb = base_model.paligemma_with_expert.embed_image(dbg_images[0])
                        print(f"    img_emb shape (per image): {img_emb.shape}")
                        lang_emb = base_model.paligemma_with_expert.embed_language_tokens(lang_t)
                        print(f"    lang_emb shape: {lang_emb.shape}")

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
                if num_batches % 50 == 0:
                    print(f"    Batch {num_batches}: running avg loss = {total_loss / num_batches:.6f}")
            except Exception as e:
                print(f"  Error in batch {num_batches}: {e}")
                if num_batches == 0:
                    import traceback
                    traceback.print_exc()
                    print(f"\n  Batch keys: {sorted(batch.keys())}")
                    for k, v in batch.items():
                        if isinstance(v, torch.Tensor):
                            print(f"    {k}: shape={v.shape}, dtype={v.dtype}")
                        else:
                            print(f"    {k}: type={type(v).__name__}, val={repr(v)[:100]}")
                    break
                continue

    if num_batches > 0:
        avg_val_loss = total_loss / num_batches
        print(f"\n{'=' * 50}")
        print(f"  Validation Results")
        print(f"{'=' * 50}")
        print(f"  Validation loss:   {avg_val_loss:.6f}")
        print(f"  Batches evaluated: {num_batches}")
        print(f"  Val episodes:      {len(val_episodes)}")
        print(f"  Checkpoint:        {pretrained_dir}")
        print(f"{'=' * 50}")

        results = {
            "val_loss": avg_val_loss,
            "num_batches": num_batches,
            "val_episodes": val_episodes,
            "train_episodes": train_episodes,
            "split_seed": args.split_seed,
            "checkpoint": pretrained_dir,
        }
        results_path = os.path.join(args.output_dir, "val_results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Results saved to: {results_path}")
    else:
        print("\nWARNING: No batches were successfully evaluated.")
        print("Check the traceback above for details.")
        sys.exit(1)


if __name__ == "__main__":
    main()
