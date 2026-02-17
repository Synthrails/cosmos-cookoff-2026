# Grounded VLA Training — Full Session Context

## What This Project Does
Trains Vision-Language-Action (VLA) policies (PI0, PI0Fast, PI0.5) on a bimanual OpenArm robot using grounded observations from a Qwen3-VL → SAM3 → Depth Anything 3 perception pipeline.

---

## Environment Setup

### Two Conda Environments
- **`env1`**: Training + inference. Has custom transformers (`fix/lerobot_openpi` v4.53.3), lerobot (editable from `/home/synthrails/lerobot`), peft, torch CUDA 12.4. Does NOT have Qwen3-VL support or depth_anything_3.
- **`grounding`**: Preprocessing/grounding pipeline. Has latest transformers (with Qwen3-VL), torch CUDA 12.4. Needs `depth_anything_3` installed (currently MISSING — install with `pip install git+https://github.com/ByteDance-Seed/Depth-Anything-3.git`).

### Key Packages in env1
- `transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi` (v4.53.3)
- `tokenizers>=0.21,<0.22` (v0.21.4)
- `peft==0.18.1`
- `lerobot==0.4.4` (editable from `/home/synthrails/lerobot/src`)

---

## Datasets

### 1. grab-things-merged (original training dataset)
- **Location**: `/home/synthrails/Synth1/openarm/datasets/grab-things-merged`
- **Grounded output**: `/home/synthrails/grounded_vla_training/outputs/grab-things-merged-grounded`
- **LeRobot dataset**: `/home/synthrails/grounded_vla_training/outputs/grounded-grab-things-lerobot/grounded-grab-things`
- 100 episodes original → filtered to 78 episodes (dropped "pick fruit" and "pick snack" tasks)
- 29,837 frames, 2 cameras (camera1 from cam_0, camera3 from cam_4), 8-DOF right arm (joints 8-15)
- Created by: `scripts/create_grounded_lerobot_dataset.py`
- Uploaded to GCS: `gs://grounded-vla-training/`

### 2. pick_apple_2 (new dataset — IN PROGRESS)
- **Raw location**: `/home/synthrails/Synth1/openarm/datasets/pick_apple_2`
- **Task**: "Pick up the apple and place it in the tray"
- 77 episodes, 19,420 frames, 3 cameras (cam_0, cam_2, cam_4), 16-DOF, 30fps
- **cam_0**: wrist camera on active (right) arm — KEEP as camera1
- **cam_2**: overhead/static view — KEEP as camera2
- **cam_4**: wrist camera on stale (left) arm — DROP
- Left arm joints 0-7 are static (std < 0.07), right arm joints 8-15 are active

#### Raw RGB LeRobot dataset (already created)
- **Output**: `/home/synthrails/grounded_vla_training/outputs/pick-apple-lerobot/pick-apple`
- Created by: `scripts/create_pick_apple_lerobot_dataset.py`
- 19,420 frames, 77 episodes, 2 cameras (camera1, camera2), 8-DOF right arm
- This is raw RGB, NOT grounded observations

#### Grounded preprocessing (FAILED — needs re-run)
- **Output dir**: `/home/synthrails/grounded_vla_training/outputs/pick_apple_2-grounded`
- Ran with tracking mode but `depth_anything_3` was missing from grounding env
- **ALL 58,260 frames have success=false** — blank placeholder images
- **Must re-run after installing depth_anything_3**
- Plan: run on H200 VM for speed, using 2B Qwen model + parallel cameras

---

## Trained Model Checkpoints

All trained on grab-things-merged grounded dataset (78 episodes, camera1+camera3, 8-DOF).

### PI0 (loss 0.121 at 10K steps)
- **Local**: `~/grounded_vla_training/outputs/checkpoints/pi0_lora/pretrained_model/`
- **GCS**: `gs://grounded-vla-training/checkpoints/pi0_lora/`
- Base model: `lerobot/pi0_base`
- LoRA r=16, targets q/k/v/o_proj, ~9M trainable params
- Normalization: MEAN_STD for state/action

### PI0Fast (loss 5.5 at 10K steps — POOR convergence)
- **Local**: `~/grounded_vla_training/outputs/checkpoints/pi0fast_lora/pretrained_model/`
- **GCS**: `gs://grounded-vla-training/checkpoints/pi0fast_lora/`
- Base model: `lerobot/pi0fast-base` (note: hyphen, not underscore)
- High gradient norms, didn't converge well

### PI0.5 (loss 0.089 at 10K steps — BEST)
- **Local**: `~/grounded_vla_training/outputs/checkpoints/pi05_lora/pi05_lora/last/pretrained_model/`
- **GCS**: `gs://grounded-vla-training/checkpoints/pi05_lora/`
- Base model: `lerobot/pi05_base`
- LoRA r=16, chunk_size=50 (50-step action chunks)
- Normalization: QUANTILES for state/action

### Checkpoint structure (all three)
```
pretrained_model/
  adapter_config.json      # PEFT config, points to base model
  adapter_model.safetensors # LoRA weights (~35MB)
  config.json              # Policy config (features, action dim, etc.)
  policy_preprocessor.json # Normalization pipeline config
  policy_postprocessor.json
  policy_preprocessor_step_*.safetensors  # Normalization stats
  policy_postprocessor_step_*.safetensors
  train_config.json
```

---

## Training on Nebius H200 VMs

### Setup Script
- `scripts/setup_cloud.sh` — sets up Python venv, installs all deps, downloads from GCS
- Uses `~/venv` (Ubuntu 24.04 PEP 668 workaround)
- Must run `huggingface-cli login` for gated PaLI-Gemma model

### Training Scripts (Nebius)
- `scripts/nebius_train_pi0.sh` — PI0 training
- `scripts/nebius_train_pi0fast.sh` — PI0Fast training
- `scripts/nebius_train_pi05.sh` — PI0.5 training (batch_size=4)

### Training CLI Pattern
```bash
python3 -m lerobot.scripts.lerobot_train \
    --policy.type=pi0 \
    --policy.pretrained_path=lerobot/pi0_base \
    --policy.push_to_hub=false \
    --dataset.repo_id=grounded-grab-things \
    --dataset.root="${DATASET_ROOT}" \
    --output_dir="${OUTPUT_DIR}" \
    --batch_size=8 --steps=10000 --save_freq=2000 --log_freq=100 \
    --wandb.enable=true --wandb.project=grounded-vla \
    --peft.method_type=LORA \
    --peft.target_modules='["q_proj","k_proj","v_proj","o_proj"]'
```

### Key Training Notes
- `--policy.pretrained_path` (not `--policy.path`) for base model
- `--policy.push_to_hub=false` required to skip repo_id validation
- Resume: `--resume --config_path=${OUTPUT_DIR}/checkpoints/last/pretrained_model/train_config.json`
- Model IDs are inconsistent: `pi0_base` (underscore), `pi0fast-base` (hyphen), `pi05_base` (underscore)

---

## Robot Inference

### Modified File: `/home/synthrails/Synth1/openarm/openarm/damiao/run_policy.py`

Changes made:
1. **`load_policy()`** — detects PEFT checkpoints via `adapter_config.json`, calls `_load_peft_policy()`
2. **`_load_peft_policy()`** — loads base model → overrides config with checkpoint's features → applies LoRA → loads preprocessor/postprocessor from checkpoint
3. **`--right-arm-only` flag** — reads state from `follower_r` CAN bus only (8-DOF), sends actions to `follower_r` only, left arm holds home
4. **CAN bus name resolution** — finds `follower_r` by channel name (not hardcoded index)
5. **Preprocessor pipeline** — when `policy._pi_preprocessor` exists, uses lerobot's full pipeline (normalization, tokenization, device) instead of manual `prepare_observation()`

### Run Command
```bash
cd /home/synthrails/Synth1/openarm

python -m openarm.damiao.run_policy \
    --policy ~/grounded_vla_training/outputs/checkpoints/pi05_lora/pi05_lora/last/pretrained_model \
    --cameras 0 5 \
    --camera-names camera1 camera3 \
    --right-arm-only \
    --task "Pick up the soda can and place it in the box"
```

### Physical Setup
- CAN buses detected: `['follower_l', 'leader_l', 'follower_r', 'leader_r']`
- follower_l and follower_r have motors, leader buses are empty
- Camera 0 → `/dev/video0`, Camera 5 → `/dev/video5` (NO `/dev/video4`!)
- 8 motors per arm (J1-J8): DM8009 (J1-J2), DM4340 (J3-J4), DM4310 (J5-J8)
- Home position (final waypoint, left arm, radians): `[0.0, -0.8, 0.0, 0.5, -0.3, 0.0, 0.0, 0.0]`

### End-to-End Inference Test (verified working)
```python
# Dummy test produced valid 8-DOF actions:
# [ 0.051, -0.022, -0.008, 1.041, 0.030, 0.080, -0.124, -0.043]
# Range: [-0.124, 1.041] (radians) — reasonable joint positions
```

---

## Perception Pipeline Architecture

```
RGB Frame + Task Instruction
    ↓
[Qwen3-VL] → Detects objects with roles (Effector/Target/Receptacle) + bounding boxes
    ↓
[SAM3] → Segments each detected object using bounding boxes + text prompts
    ↓
[Depth Anything 3] → Estimates relative depth map
    ↓
[Masking + Colorization] → Applies segmentation masks to depth → colorized grounded observation
```

### Two Segmentation Modes
- **per_frame**: SAM3 runs independently on each frame (slower, more robust)
- **tracking**: SAM3 Video streaming — Qwen runs on keyframes, SAM3 tracks between (faster)

### Config: `config/pipeline.yaml`
- Qwen: `Qwen/Qwen3-VL-8B-Instruct` (or 2B for speed)
- SAM: `facebook/sam3`
- DA3: `depth-anything/DA3-BASE` (120M params, ~23ms/frame)
- Observation mode: "hybrid" (side-by-side depth + RGB)
- Tracking keyframe interval: 30 frames (15 for wrist cameras)

---

## Current State / What Needs To Be Done

### Immediate Next Steps
1. **Fix grounding preprocessing for pick_apple_2**:
   - Install `depth_anything_3` in grounding env (or on H200 VM)
   - Re-run preprocessing (delete old failed outputs first: `rm -rf ~/grounded_vla_training/outputs/pick_apple_2-grounded/*`)
   - Recommended: run on H200 with `--model_id Qwen/Qwen3-VL-2B-Instruct` + parallel cameras for speed
   - Only process cam_0 and cam_2 (skip cam_4)

2. **Build grounded LeRobot dataset from pick_apple_2**:
   - After preprocessing succeeds, create a new `create_grounded_lerobot_dataset.py` variant for pick_apple_2
   - Map: cam_0 → camera1, cam_2 → camera2 (drop cam_4)
   - Slice joints 8-15 (right arm only, 8-DOF)
   - Output: grounded images + state/action in LeRobot format

3. **Train PI0 on pick_apple_2**:
   - Upload grounded dataset to GCS
   - Train on H200 VM (same workflow as before)
   - Consider training from the existing PI0 checkpoint (transfer learning) or from base

### Open Questions
- Should pick_apple_2 training continue from existing grab-things checkpoints or train fresh from base?
- Camera naming: existing models use camera1+camera3, new dataset uses camera1+camera2 — feature name mismatch if continuing from existing checkpoint
- PI0Fast had poor convergence — consider higher LoRA rank (r=64), lower LR, or full training of action expert head

---

## File Map

### Scripts
- `scripts/preprocess_dataset.py` — Grounding pipeline runner (Qwen→SAM3→DA3)
- `scripts/create_grounded_lerobot_dataset.py` — Builds grounded LeRobot dataset (grab-things)
- `scripts/create_pick_apple_lerobot_dataset.py` — Builds raw RGB LeRobot dataset (pick_apple_2)
- `scripts/test_perception.py` — Test perception pipeline on sample frames
- `scripts/setup_cloud.sh` — Nebius VM setup
- `scripts/nebius_train_pi0.sh` / `pi0fast` / `pi05` — Cloud training scripts
- `scripts/train_pi0.sh` / `pi0fast` / `pi05` — Local training scripts

### Perception
- `perception/grounding_pipeline.py` — Main pipeline orchestrator
- `perception/qwen_grounder.py` — Qwen3-VL object detection (imports `Qwen3VLForConditionalGeneration`)
- `perception/sam_segmenter.py` — SAM3 per-frame segmentation
- `perception/sam_tracker.py` — SAM3 Video tracking mode
- `perception/depth_estimator.py` — Depth Anything 3

### Config
- `config/pipeline.yaml` — Perception pipeline config
- `config/training.yaml` — Training config (modified)
- `config/training_pi0.yaml` / `pi0_5` / `pi0fast` — Per-model training configs

### External Codebases
- `/home/synthrails/lerobot/` — LeRobot (editable install in env1)
- `/home/synthrails/Synth1/openarm/` — OpenArm robot control (modified run_policy.py)
