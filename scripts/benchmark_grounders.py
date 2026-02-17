"""
Benchmark the full perception pipeline: Qwen grounder, SAM3 segmenter,
Depth Pro estimator, and mask+colorize post-processing.

Measures per-module and total per-frame latency on real dataset frames
with torch.cuda.synchronize() for accurate GPU timing.

Usage:
    python -m scripts.benchmark_grounders \
        --dataset_dir /path/to/dataset \
        --num_frames 10 \
        --camera cam_0

    # Grounder only (skip SAM3 + Depth Pro)
    python -m scripts.benchmark_grounders \
        --dataset_dir /path/to/dataset \
        --stages grounder

    # Specific Qwen model
    python -m scripts.benchmark_grounders \
        --dataset_dir /path/to/dataset \
        --qwen_model_id Qwen/Qwen3-VL-2B-Instruct
"""

import argparse
import json
import logging
import os
import time
from datetime import datetime

import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

ALL_STAGES = ("grounder", "sam", "depth", "postprocess")


def _sync():
    """GPU sync for accurate timing."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_pipeline(
    frames: list,
    task: str,
    qwen_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    warmup_frames: int = 2,
    stages: tuple[str, ...] = ALL_STAGES,
    output_dir: str | None = None,
) -> dict:
    """Benchmark the perception pipeline with per-module timing.

    Loads models sequentially (same as real inference) to measure
    realistic latency on a single GPU.

    Args:
        frames: List of (frame_index, PIL.Image) tuples.
        task: Task instruction string.
        qwen_model_id: Qwen model to benchmark.
        warmup_frames: Warmup frames (not counted in timing).
        stages: Which stages to benchmark.
        output_dir: If set, save per-frame visualizations.

    Returns:
        Dict with per-module and total timing stats.
    """
    from perception.qwen_grounder import QwenGrounder
    from perception.sam_segmenter import SAMSegmenter
    from perception.depth_estimator import DepthEstimator
    from perception.grounding_pipeline import colorize_depth

    do_sam = "sam" in stages
    do_depth = "depth" in stages
    do_post = "postprocess" in stages

    vis_dir = None
    if output_dir:
        from perception.visualize import save_grounding_visualization
        vis_dir = os.path.join(output_dir, "frames")
        os.makedirs(vis_dir, exist_ok=True)

    bench_frames = frames[warmup_frames:]
    if not bench_frames:
        return {"error": "No frames after warmup"}

    # Per-frame records: each is {grounder, sam, depth, postprocess, total}
    records = []

    # =====================================================================
    # Phase 1: Grounder
    # =====================================================================
    logger.info("=" * 60)
    logger.info("Loading grounder: %s", qwen_model_id)
    _sync()
    t0 = time.perf_counter()
    grounder = QwenGrounder(model_id=qwen_model_id)
    _sync()
    grounder_load = time.perf_counter() - t0
    logger.info("  Grounder load: %.2fs", grounder_load)

    # Warmup
    for i, (idx, img) in enumerate(frames[:warmup_frames]):
        logger.info("  Warmup %d/%d (frame %d)", i + 1, warmup_frames, idx)
        _sync()
        grounder.ground(img, task)
        _sync()

    # Benchmark grounder
    grounding_results = []
    for i, (idx, img) in enumerate(bench_frames):
        _sync()
        t0 = time.perf_counter()
        result = grounder.ground(img, task)
        _sync()
        elapsed = time.perf_counter() - t0

        grounding_results.append(result)
        n_obj = len(result.objects) if result.success else 0
        records.append({"frame_idx": idx, "grounder": elapsed, "n_objects": n_obj})
        logger.info("  Grounder frame %d: %.3fs, %d objects", idx, elapsed, n_obj)

        if vis_dir:
            vis_path = os.path.join(vis_dir, f"grounder_frame{idx:04d}.png")
            save_grounding_visualization(
                img, result, vis_path,
                title=f"Grounder | Frame {idx} | {elapsed:.3f}s | {n_obj} objects",
            )

    grounder.unload()

    # =====================================================================
    # Phase 2: SAM3 segmenter
    # =====================================================================
    if do_sam:
        logger.info("=" * 60)
        logger.info("Loading SAM3 segmenter")
        _sync()
        t0 = time.perf_counter()
        segmenter = SAMSegmenter()
        _sync()
        sam_load = time.perf_counter() - t0
        logger.info("  SAM3 load: %.2fs", sam_load)

        # Warmup SAM with first bench frame
        if grounding_results[0].objects:
            _sync()
            segmenter.segment(bench_frames[0][1], grounding_results[0].objects)
            _sync()

        seg_results = []
        for i, ((idx, img), gr) in enumerate(zip(bench_frames, grounding_results)):
            if not gr.success or not gr.objects:
                records[i]["sam"] = 0.0
                records[i]["n_masks"] = 0
                seg_results.append(None)
                continue

            _sync()
            t0 = time.perf_counter()
            seg = segmenter.segment(img, gr.objects)
            _sync()
            elapsed = time.perf_counter() - t0

            records[i]["sam"] = elapsed
            records[i]["n_masks"] = len(seg.masks)
            seg_results.append(seg)
            logger.info("  SAM3 frame %d: %.3fs, %d masks", idx, elapsed, len(seg.masks))

        segmenter.unload()
    else:
        sam_load = 0.0
        seg_results = [None] * len(bench_frames)

    # =====================================================================
    # Phase 3: Depth Pro
    # =====================================================================
    if do_depth:
        logger.info("=" * 60)
        logger.info("Loading Depth Pro")
        _sync()
        t0 = time.perf_counter()
        estimator = DepthEstimator()
        _sync()
        depth_load = time.perf_counter() - t0
        logger.info("  Depth Pro load: %.2fs", depth_load)

        # Warmup
        _sync()
        estimator.estimate(bench_frames[0][1])
        _sync()

        depth_results = []
        for i, (idx, img) in enumerate(bench_frames):
            _sync()
            t0 = time.perf_counter()
            depth = estimator.estimate(img)
            _sync()
            elapsed = time.perf_counter() - t0

            records[i]["depth"] = elapsed
            depth_results.append(depth)
            logger.info("  Depth frame %d: %.3fs, range [%.2f, %.2f]m",
                        idx, elapsed, depth.min(), depth.max())

        estimator.unload()
    else:
        depth_load = 0.0
        depth_results = [None] * len(bench_frames)

    # =====================================================================
    # Phase 4: Mask + Colorize (CPU post-processing)
    # =====================================================================
    if do_post and do_sam and do_depth:
        logger.info("=" * 60)
        logger.info("Post-processing: mask + colorize")

        for i, ((idx, img), seg, depth) in enumerate(
            zip(bench_frames, seg_results, depth_results)
        ):
            h, w = img.size[1], img.size[0]
            t0 = time.perf_counter()

            if seg and seg.masks:
                combined_mask = np.zeros((h, w), dtype=bool)
                for m in seg.masks:
                    combined_mask |= m.mask
                masked_depth = depth.copy()
                masked_depth[~combined_mask] = 0.0
            else:
                masked_depth = depth.copy()

            colorize_depth(masked_depth)
            elapsed = time.perf_counter() - t0

            records[i]["postprocess"] = elapsed
            logger.info("  Postprocess frame %d: %.4fs", idx, elapsed)

    # =====================================================================
    # Compute stats
    # =====================================================================
    for r in records:
        r["total"] = sum(r.get(s, 0.0) for s in ALL_STAGES)

    def _stats(key):
        vals = np.array([r.get(key, 0.0) for r in records])
        if vals.sum() == 0:
            return None
        return {
            "mean_s": round(float(vals.mean()), 4),
            "median_s": round(float(np.median(vals)), 4),
            "std_s": round(float(vals.std()), 4),
            "p95_s": round(float(np.percentile(vals, 95)), 4),
            "min_s": round(float(vals.min()), 4),
            "max_s": round(float(vals.max()), 4),
        }

    result = {
        "qwen_model_id": qwen_model_id,
        "num_frames": len(bench_frames),
        "warmup_frames": warmup_frames,
        "load_times": {
            "grounder": round(grounder_load, 3),
            "sam": round(sam_load, 3),
            "depth": round(depth_load, 3),
        },
        "per_stage": {},
        "per_frame": records,
    }

    for key in (*ALL_STAGES, "total"):
        s = _stats(key)
        if s:
            result["per_stage"][key] = s

    return result


def print_results(stats: dict) -> None:
    """Print a formatted results table."""
    if "error" in stats:
        print(f"ERROR: {stats['error']}")
        return

    print("\n" + "=" * 95)
    print(f"PERCEPTION PIPELINE BENCHMARK — {stats['qwen_model_id']}")
    print(f"  {stats['num_frames']} frames (+{stats['warmup_frames']} warmup)")
    print("=" * 95)

    # Load times
    lt = stats["load_times"]
    print(f"\nModel load times:  Grounder={lt['grounder']:.1f}s  "
          f"SAM3={lt['sam']:.1f}s  DepthPro={lt['depth']:.1f}s  "
          f"Total={sum(lt.values()):.1f}s")

    # Per-stage table
    print(f"\n{'Stage':<15} {'Mean':>8} {'Median':>8} {'Std':>8} {'P95':>8} {'Min':>8} {'Max':>8}")
    print("-" * 95)

    for stage in (*ALL_STAGES, "total"):
        s = stats["per_stage"].get(stage)
        if not s:
            continue
        label = stage.capitalize() if stage != "postprocess" else "Mask+Color"
        if stage == "total":
            print("-" * 95)
            label = "TOTAL"
        print(f"  {label:<13} {s['mean_s']:>7.3f}s {s['median_s']:>7.3f}s "
              f"{s['std_s']:>7.3f}s {s['p95_s']:>7.3f}s "
              f"{s['min_s']:>7.3f}s {s['max_s']:>7.3f}s")

    # Percentage breakdown
    total_mean = stats["per_stage"].get("total", {}).get("mean_s", 0)
    if total_mean > 0:
        print(f"\nTime breakdown (% of {total_mean:.3f}s total):")
        for stage in ALL_STAGES:
            s = stats["per_stage"].get(stage)
            if s:
                pct = 100 * s["mean_s"] / total_mean
                bar = "#" * int(pct / 2)
                label = stage.capitalize() if stage != "postprocess" else "Mask+Color"
                print(f"  {label:<13} {pct:5.1f}%  {bar}")

    # Throughput
    if total_mean > 0:
        fps = 1.0 / total_mean
        print(f"\nThroughput: {fps:.2f} frames/sec ({total_mean * 1000:.0f}ms/frame)")

    print("=" * 95)
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark perception pipeline (grounder + SAM3 + Depth Pro)",
    )
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument(
        "--output_dir", type=str,
        default="/home/synthrails/grounded_vla_training/outputs/benchmark",
    )
    parser.add_argument("--num_frames", type=int, default=10)
    parser.add_argument("--warmup_frames", type=int, default=2)
    parser.add_argument(
        "--camera", type=str, default="cam_0",
        help="Camera to use (default: cam_0)",
    )
    parser.add_argument(
        "--qwen_model_id", type=str, default="Qwen/Qwen3-VL-8B-Instruct",
        help="Qwen model to benchmark (default: 8B). Use Qwen/Qwen3-VL-2B-Instruct for 2B.",
    )
    parser.add_argument(
        "--stages", type=str, default="all",
        help="Comma-separated stages: grounder,sam,depth,postprocess or 'all' (default: all)",
    )
    args = parser.parse_args()

    # Parse stages
    if args.stages == "all":
        stages = ALL_STAGES
    else:
        stages = tuple(s.strip() for s in args.stages.split(","))
        for s in stages:
            if s not in ALL_STAGES:
                parser.error(f"Unknown stage: {s}. Choose from: {ALL_STAGES}")

    logger.info("Stages: %s", stages)
    logger.info("Qwen model: %s", args.qwen_model_id)
    logger.info("Frames: %d (+ %d warmup)", args.num_frames, args.warmup_frames)

    # Extract frames
    from scripts.test_perception import extract_sample_frames, get_task_description

    task = get_task_description(args.dataset_dir)
    logger.info("Task: '%s'", task)

    total_needed = args.num_frames + args.warmup_frames
    camera_frames = extract_sample_frames(
        args.dataset_dir, num_frames=total_needed, camera=args.camera,
    )
    cam_name = list(camera_frames.keys())[0]
    frames = camera_frames[cam_name]
    logger.info("Using %d frames from %s", len(frames), cam_name)

    # Output dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"benchmark_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    # Run benchmark
    stats = benchmark_pipeline(
        frames, task,
        qwen_model_id=args.qwen_model_id,
        warmup_frames=args.warmup_frames,
        stages=stages,
        output_dir=output_dir,
    )

    # Print results
    print_results(stats)

    # Save JSON
    results_path = os.path.join(output_dir, "benchmark_results.json")
    with open(results_path, "w") as f:
        json.dump({
            "timestamp": timestamp,
            "dataset_dir": args.dataset_dir,
            "camera": cam_name,
            "task": task,
            "stages": list(stages),
            **stats,
        }, f, indent=2)

    logger.info("Results + visualizations saved to %s", output_dir)


if __name__ == "__main__":
    main()
