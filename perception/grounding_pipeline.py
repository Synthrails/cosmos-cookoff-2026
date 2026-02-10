"""
Full Grounding Pipeline: Chains Qwen3-VL → SAM3 → DA3 to produce
a colorized masked depth image showing only task-relevant objects.

This is the core perception pipeline that converts a raw RGB image + task
instruction into the "grounded observation" used for Pi-0 training.
"""

import logging
import time
from dataclasses import dataclass, field

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
from PIL import Image

from utils.device import get_device

from perception.depth_estimator import DepthEstimator
from perception.qwen_grounder import (
    DetectedObject,
    GroundingResult,
    QwenGrounder,
)
from perception.sam_segmenter import SAMSegmenter, SegmentationResult
from perception.sam_tracker import SAMTracker

logger = logging.getLogger(__name__)


@dataclass
class GroundedObservation:
    """Complete output from the grounding pipeline for a single frame."""
    # Core outputs
    grounded_depth: np.ndarray          # [H, W, 3] uint8 colorized masked depth
    masked_depth_raw: np.ndarray        # [H, W] float32 depth in meters (bg=0)
    raw_depth: np.ndarray               # [H, W] float32 full depth in meters

    # Intermediate results
    grounding: GroundingResult          # Qwen bounding boxes
    segmentation: SegmentationResult    # SAM3 masks
    objects: list[DetectedObject] = field(default_factory=list)

    # Metadata
    success: bool = True
    error_message: str = ""
    timings: dict[str, float] = field(default_factory=dict)


def colorize_depth(
    depth: np.ndarray,
    colormap: str = "turbo",
    vmin: float | None = None,
    vmax: float | None = None,
) -> np.ndarray:
    """Convert a float depth map to a colorized RGB uint8 image.

    Args:
        depth: [H, W] float32 depth map. Zeros are treated as background.
        colormap: Matplotlib colormap name.
        vmin: Min depth for normalization. None = auto from non-zero values.
        vmax: Max depth for normalization. None = auto from non-zero values.

    Returns:
        [H, W, 3] uint8 RGB colorized depth image. Background pixels = black.
    """
    mask = depth > 0
    if not mask.any():
        return np.zeros((*depth.shape, 3), dtype=np.uint8)

    valid = depth[mask]
    if vmin is None:
        vmin = float(valid.min())
    if vmax is None:
        vmax = float(valid.max())

    # Avoid division by zero
    if vmax <= vmin:
        vmax = vmin + 1.0

    # Normalize to [0, 1]
    normalized = np.clip((depth - vmin) / (vmax - vmin), 0.0, 1.0)

    # Apply colormap
    cmap = cm.get_cmap(colormap)
    colored = cmap(normalized)[:, :, :3]  # Drop alpha channel
    colored = (colored * 255).astype(np.uint8)

    # Set background to black
    colored[~mask] = 0

    return colored


class GroundingPipeline:
    """Chains Qwen3-VL → SAM3 → DA3 to produce grounded observations.

    Manages GPU memory by loading/unloading models sequentially.

    Usage:
        pipeline = GroundingPipeline()
        result = pipeline.process(image, "Pick up the soda can")
        grounded_obs = result.grounded_depth  # [H, W, 3] uint8
    """

    VALID_OBSERVATION_MODES = ("depth_only", "hybrid")

    def __init__(
        self,
        qwen_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
        sam_model_id: str = "facebook/sam3",
        depth_model_id: str = "depth-anything/DA3-BASE",
        device: str | None = None,
        depth_colormap: str = "turbo",
        depth_vmin: float | None = None,
        depth_vmax: float | None = None,
        keep_all_loaded: bool = False,
        observation_mode: str = "depth_only",
        segmentation_mode: str = "per_frame",
        tracker_score_threshold: float = 0.3,
    ):
        """Initialize pipeline configuration.

        Args:
            qwen_model_id: Qwen3-VL model identifier.
            sam_model_id: SAM3 model identifier.
            depth_model_id: Depth Anything 3 model identifier.
            device: Device for inference. None = auto-detect.
            depth_colormap: Colormap for depth visualization.
            depth_vmin: Fixed min depth (meters). None=auto.
            depth_vmax: Fixed max depth (meters). None=auto.
            keep_all_loaded: If True, keep all models on GPU (needs ~40GB).
                If False, load/unload sequentially (fits on 24GB).
            observation_mode: "depth_only" (colorized masked depth) or
                "hybrid" (side-by-side depth on left, RGB on right).
            segmentation_mode: "per_frame" (SAM3 per image) or
                "tracking" (SAM3 Video streaming).
            tracker_score_threshold: Min score for tracked masks.
        """
        if observation_mode not in self.VALID_OBSERVATION_MODES:
            raise ValueError(
                f"observation_mode must be one of {self.VALID_OBSERVATION_MODES}, "
                f"got {observation_mode!r}"
            )
        self.device = device or get_device()
        self.depth_colormap = depth_colormap
        self.depth_vmin = depth_vmin
        self.depth_vmax = depth_vmax
        self.keep_all_loaded = keep_all_loaded
        self.observation_mode = observation_mode
        self.segmentation_mode = segmentation_mode
        self._tracker_score_threshold = tracker_score_threshold

        self._qwen_id = qwen_model_id
        self._sam_id = sam_model_id
        self._depth_id = depth_model_id

        self._grounder: QwenGrounder | None = None
        self._segmenter: SAMSegmenter | None = None
        self._depth_estimator: DepthEstimator | None = None
        self._tracker: SAMTracker | None = None

    def _load_grounder(self) -> QwenGrounder:
        if self._grounder is None:
            self._grounder = QwenGrounder(model_id=self._qwen_id, device=self.device)
        return self._grounder

    def _unload_grounder(self) -> None:
        if self._grounder is not None:
            self._grounder.unload()
            self._grounder = None

    def _load_segmenter(self) -> SAMSegmenter:
        if self._segmenter is None:
            self._segmenter = SAMSegmenter(model_id=self._sam_id, device=self.device)
        return self._segmenter

    def _unload_segmenter(self) -> None:
        if self._segmenter is not None:
            self._segmenter.unload()
            self._segmenter = None

    def _load_depth_estimator(self) -> DepthEstimator:
        if self._depth_estimator is None:
            self._depth_estimator = DepthEstimator(
                model_id=self._depth_id, device=self.device,
            )
        return self._depth_estimator

    def _unload_depth_estimator(self) -> None:
        if self._depth_estimator is not None:
            self._depth_estimator.unload()
            self._depth_estimator = None

    def _load_tracker(self) -> SAMTracker:
        if self._tracker is None:
            self._tracker = SAMTracker(
                model_id=self._sam_id,
                device=self.device,
                score_threshold=self._tracker_score_threshold,
            )
        return self._tracker

    def _unload_tracker(self) -> None:
        if self._tracker is not None:
            self._tracker.unload()
            self._tracker = None

    def compose_observation(
        self,
        colorized_depth: np.ndarray,
        rgb_image: Image.Image,
    ) -> np.ndarray:
        """Compose the final grounded observation based on observation_mode.

        Args:
            colorized_depth: [H, W, 3] uint8 colorized masked depth image.
            rgb_image: Original RGB PIL Image.

        Returns:
            [H, W, 3] uint8 observation image.
        """
        if self.observation_mode == "depth_only":
            return colorized_depth

        # hybrid: side-by-side depth (left) + RGB (right), same [H, W, 3] output
        h, w = colorized_depth.shape[:2]
        half_w = w // 2

        # Resize depth to left half
        depth_pil = Image.fromarray(colorized_depth)
        depth_left = np.array(depth_pil.resize((half_w, h), Image.LANCZOS))

        # Resize RGB to right half
        rgb_right = np.array(rgb_image.resize((w - half_w, h), Image.LANCZOS))

        return np.concatenate([depth_left, rgb_right], axis=1)

    def process(
        self,
        image: Image.Image,
        task_instruction: str,
    ) -> GroundedObservation:
        """Run the full grounding pipeline on a single image.

        Steps:
            1. Qwen3-VL: image + instruction → bounding boxes
            2. SAM3: image + boxes → instance masks
            3. DA3: image → metric depth
            4. Apply masks to depth → masked depth
            5. Colorize → grounded observation

        Args:
            image: RGB PIL Image.
            task_instruction: Natural language task description.

        Returns:
            GroundedObservation with all intermediate and final results.
        """
        image = image.convert("RGB")
        timings = {}
        h, w = image.height, image.width

        # --- Step 1: Qwen grounding ---
        t0 = time.time()
        grounder = self._load_grounder()
        grounding = grounder.ground(image, task_instruction)
        timings["grounder"] = time.time() - t0
        logger.info(
            "Grounder: %d objects in %.1fs",
            len(grounding.objects), timings["grounder"],
        )

        if not self.keep_all_loaded:
            self._unload_grounder()

        if not grounding.success or not grounding.objects:
            logger.warning("Grounding failed or empty, using full-image fallback")
            # Fallback: use full depth (no masking)
            return self._fallback_depth_only(image, grounding, timings)

        # --- Step 2: SAM3 segmentation ---
        t0 = time.time()
        segmenter = self._load_segmenter()
        segmentation = segmenter.segment(image, grounding.objects)
        timings["sam"] = time.time() - t0
        logger.info(
            "SAM3: %d masks in %.1fs", len(segmentation.masks), timings["sam"],
        )

        if not self.keep_all_loaded:
            self._unload_segmenter()

        # --- Step 3: DA3 estimation ---
        t0 = time.time()
        estimator = self._load_depth_estimator()
        raw_depth = estimator.estimate(image)
        timings["depth"] = time.time() - t0
        logger.info(
            "Depth: range [%.2f, %.2f]m in %.1fs",
            raw_depth.min(), raw_depth.max(), timings["depth"],
        )

        if not self.keep_all_loaded:
            self._unload_depth_estimator()

        # --- Step 4: Apply segmentation masks to depth ---
        if segmentation.masks:
            combined_mask = np.zeros((h, w), dtype=bool)
            for seg_mask in segmentation.masks:
                combined_mask |= seg_mask.mask
            masked_depth = raw_depth.copy()
            masked_depth[~combined_mask] = 0.0
        else:
            logger.warning("No SAM masks, falling back to full depth")
            masked_depth = raw_depth.copy()

        # --- Step 5: Colorize masked depth ---
        grounded_depth = colorize_depth(
            masked_depth,
            colormap=self.depth_colormap,
            vmin=self.depth_vmin,
            vmax=self.depth_vmax,
        )

        # --- Step 6: Compose observation (depth_only or hybrid) ---
        grounded_depth = self.compose_observation(grounded_depth, image)

        timings["total"] = sum(timings.values())

        return GroundedObservation(
            grounded_depth=grounded_depth,
            masked_depth_raw=masked_depth,
            raw_depth=raw_depth,
            grounding=grounding,
            segmentation=segmentation,
            objects=grounding.objects,
            success=True,
            timings=timings,
        )

    def _fallback_depth_only(
        self,
        image: Image.Image,
        grounding: GroundingResult,
        timings: dict[str, float],
    ) -> GroundedObservation:
        """Fallback when grounding fails: return full depth without masking."""
        h, w = image.height, image.width

        t0 = time.time()
        estimator = self._load_depth_estimator()
        raw_depth = estimator.estimate(image)
        timings["depth"] = time.time() - t0

        if not self.keep_all_loaded:
            self._unload_depth_estimator()

        grounded_depth = colorize_depth(
            raw_depth,
            colormap=self.depth_colormap,
            vmin=self.depth_vmin,
            vmax=self.depth_vmax,
        )
        grounded_depth = self.compose_observation(grounded_depth, image)

        empty_seg = SegmentationResult(
            combined_mask=np.zeros((h, w), dtype=np.int32),
        )

        timings["total"] = sum(timings.values())

        return GroundedObservation(
            grounded_depth=grounded_depth,
            masked_depth_raw=raw_depth.copy(),
            raw_depth=raw_depth,
            grounding=grounding,
            segmentation=empty_seg,
            objects=grounding.objects,
            success=True,
            error_message="Grounding fallback: used full depth",
            timings=timings,
        )

    def process_batch(
        self,
        images: list[Image.Image],
        task_instruction: str,
    ) -> list[GroundedObservation]:
        """Process multiple images with model reuse.

        Loads each model once, processes all images, then unloads.
        More efficient than calling process() in a loop.

        Args:
            images: List of RGB PIL Images.
            task_instruction: Shared task instruction.

        Returns:
            List of GroundedObservation, one per image.
        """
        # Phase 1: Ground all images with Qwen
        grounder = self._load_grounder()
        groundings = []
        for i, img in enumerate(images):
            img = img.convert("RGB")
            grounding = grounder.ground(img, task_instruction)
            groundings.append(grounding)
            logger.info("Qwen [%d/%d]: %d objects", i + 1, len(images), len(grounding.objects))
        if not self.keep_all_loaded:
            self._unload_grounder()

        # Phase 2: Segment all images with SAM3
        segmenter = self._load_segmenter()
        segmentations = []
        for i, (img, grounding) in enumerate(zip(images, groundings)):
            img = img.convert("RGB")
            if grounding.success and grounding.objects:
                seg = segmenter.segment(img, grounding.objects)
            else:
                h, w = img.height, img.width
                seg = SegmentationResult(
                    combined_mask=np.zeros((h, w), dtype=np.int32),
                )
            segmentations.append(seg)
            logger.info("SAM3 [%d/%d]: %d masks", i + 1, len(images), len(seg.masks))
        if not self.keep_all_loaded:
            self._unload_segmenter()

        # Phase 3: Estimate depth for all images
        estimator = self._load_depth_estimator()
        depths = []
        for i, img in enumerate(images):
            img = img.convert("RGB")
            depth = estimator.estimate(img)
            depths.append(depth)
            logger.info("Depth [%d/%d]: range [%.2f, %.2f]m", i + 1, len(images), depth.min(), depth.max())
        if not self.keep_all_loaded:
            self._unload_depth_estimator()

        # Phase 4: Combine
        results = []
        for img, grounding, seg, raw_depth in zip(images, groundings, segmentations, depths):
            img = img.convert("RGB")
            h, w = img.height, img.width

            if seg.masks:
                combined_mask = np.zeros((h, w), dtype=bool)
                for seg_mask in seg.masks:
                    combined_mask |= seg_mask.mask
                masked_depth = raw_depth.copy()
                masked_depth[~combined_mask] = 0.0
            else:
                masked_depth = raw_depth.copy()

            grounded_depth = colorize_depth(
                masked_depth,
                colormap=self.depth_colormap,
                vmin=self.depth_vmin,
                vmax=self.depth_vmax,
            )
            grounded_depth = self.compose_observation(grounded_depth, img)

            results.append(GroundedObservation(
                grounded_depth=grounded_depth,
                masked_depth_raw=masked_depth,
                raw_depth=raw_depth,
                grounding=grounding,
                segmentation=seg,
                objects=grounding.objects,
                success=True,
            ))

        return results

    def process_episode(
        self,
        frames: list[Image.Image],
        task_instruction: str,
        keyframe_interval: int = 30,
        reset_on_object_change: bool = True,
    ) -> list[GroundedObservation]:
        """Process an episode using SAM3 Video tracking with mask prompts.

        Phase-based processing (sequential model loading):
            1. Qwen on keyframes only → bounding boxes
            2. SAM3 per-frame on keyframes → high-quality masks
            3. SAM3 Video tracking → propagate masks across all frames
            4. DA3 on all frames
            5. Combine: mask depth, colorize, compose observation

        Mask-prompted tracking is more accurate than text-prompted:
        SAM3 per-frame uses Qwen's bounding boxes + text for precise
        segmentation, then SAM3 Video propagates those masks temporally.

        Args:
            frames: List of RGB PIL Images for the episode.
            task_instruction: Natural language task description.
            keyframe_interval: Re-run Qwen every N frames.
                0 = first frame only.
            reset_on_object_change: Reset tracking session when
                re-detected objects differ from current set.

        Returns:
            List of GroundedObservation, one per frame.
        """
        if not frames:
            return []

        n = len(frames)
        frames = [f.convert("RGB") for f in frames]
        timings = {}

        # Determine keyframe indices
        if keyframe_interval <= 0:
            keyframe_indices = [0]
        else:
            keyframe_indices = list(range(0, n, keyframe_interval))

        logger.info(
            "Episode: %d frames, %d keyframes (interval=%d)",
            n, len(keyframe_indices), keyframe_interval,
        )

        # --- Phase 1: Qwen grounding on keyframes ---
        t0 = time.time()
        grounder = self._load_grounder()
        keyframe_groundings: dict[int, GroundingResult] = {}
        for ki in keyframe_indices:
            grounding = grounder.ground(frames[ki], task_instruction)
            keyframe_groundings[ki] = grounding
            logger.info(
                "Qwen keyframe %d: %d objects", ki, len(grounding.objects),
            )
        timings["grounder"] = time.time() - t0

        if not self.keep_all_loaded:
            self._unload_grounder()

        # Check first keyframe
        first_grounding = keyframe_groundings[keyframe_indices[0]]
        if not first_grounding.success or not first_grounding.objects:
            logger.warning("First keyframe grounding failed, falling back to per-frame depth")
            return self._fallback_episode_depth_only(frames, first_grounding, timings)

        # --- Phase 2: SAM3 per-frame on keyframes → high-quality masks ---
        t0 = time.time()
        segmenter = self._load_segmenter()
        keyframe_segmentations: dict[int, SegmentationResult] = {}
        for ki in keyframe_indices:
            gr = keyframe_groundings[ki]
            if gr.success and gr.objects:
                seg = segmenter.segment(frames[ki], gr.objects)
                keyframe_segmentations[ki] = seg
                logger.info(
                    "SAM3 keyframe %d: %d masks", ki, len(seg.masks),
                )
        timings["sam_keyframes"] = time.time() - t0

        if not self.keep_all_loaded:
            self._unload_segmenter()

        # Verify first keyframe has masks
        first_seg = keyframe_segmentations.get(keyframe_indices[0])
        if not first_seg or not first_seg.masks:
            logger.warning("First keyframe segmentation empty, falling back to per-frame depth")
            return self._fallback_episode_depth_only(frames, first_grounding, timings)

        # Build redetection masks map from subsequent keyframes
        redetection_masks: dict[int, list] = {}
        for ki in keyframe_indices[1:]:
            seg = keyframe_segmentations.get(ki)
            if seg and seg.masks:
                redetection_masks[ki] = seg.masks

        # --- Phase 3: SAM3 Video tracking (mask-prompted) ---
        t0 = time.time()
        tracker = self._load_tracker()
        segmentations = tracker.track_episode(
            frames,
            initial_masks=first_seg.masks,
            keyframe_interval=keyframe_interval,
            redetection_masks_by_frame=redetection_masks,
            reset_on_object_change=reset_on_object_change,
        )
        timings["sam_tracking"] = time.time() - t0
        logger.info("SAM3 tracking: %.1fs for %d frames", timings["sam_tracking"], n)

        if not self.keep_all_loaded:
            self._unload_tracker()

        # --- Phase 4: DA3 on all frames ---
        t0 = time.time()
        estimator = self._load_depth_estimator()
        depths = []
        for i, frame in enumerate(frames):
            depth = estimator.estimate(frame)
            depths.append(depth)
            if (i + 1) % 100 == 0:
                logger.info("Depth [%d/%d]", i + 1, n)
        timings["depth"] = time.time() - t0

        if not self.keep_all_loaded:
            self._unload_depth_estimator()

        # --- Phase 5: Combine ---
        results = []
        # Find the most recent keyframe grounding for each frame
        sorted_keyframes = sorted(keyframe_groundings.keys())

        for i, (frame, seg, raw_depth) in enumerate(zip(frames, segmentations, depths)):
            h, w = frame.height, frame.width

            # Find grounding from nearest preceding keyframe
            grounding_ki = sorted_keyframes[0]
            for ki in sorted_keyframes:
                if ki <= i:
                    grounding_ki = ki
                else:
                    break
            grounding = keyframe_groundings[grounding_ki]

            if seg.masks:
                combined_mask = np.zeros((h, w), dtype=bool)
                for seg_mask in seg.masks:
                    combined_mask |= seg_mask.mask
                masked_depth = raw_depth.copy()
                masked_depth[~combined_mask] = 0.0
            else:
                masked_depth = raw_depth.copy()

            grounded_depth = colorize_depth(
                masked_depth,
                colormap=self.depth_colormap,
                vmin=self.depth_vmin,
                vmax=self.depth_vmax,
            )
            grounded_depth = self.compose_observation(grounded_depth, frame)

            results.append(GroundedObservation(
                grounded_depth=grounded_depth,
                masked_depth_raw=masked_depth,
                raw_depth=raw_depth,
                grounding=grounding,
                segmentation=seg,
                objects=grounding.objects,
                success=True,
                timings=timings if i == 0 else {},
            ))

        timings["total"] = sum(v for v in timings.values())
        logger.info(
            "Episode complete: %d frames, timings: %s",
            n, {k: f"{v:.1f}s" for k, v in timings.items()},
        )
        return results

    def _fallback_episode_depth_only(
        self,
        frames: list[Image.Image],
        grounding: GroundingResult,
        timings: dict[str, float],
    ) -> list[GroundedObservation]:
        """Fallback for episode processing when grounding fails."""
        t0 = time.time()
        estimator = self._load_depth_estimator()
        results = []
        for frame in frames:
            h, w = frame.height, frame.width
            raw_depth = estimator.estimate(frame)

            grounded_depth = colorize_depth(
                raw_depth,
                colormap=self.depth_colormap,
                vmin=self.depth_vmin,
                vmax=self.depth_vmax,
            )
            grounded_depth = self.compose_observation(grounded_depth, frame)

            empty_seg = SegmentationResult(
                combined_mask=np.zeros((h, w), dtype=np.int32),
            )
            results.append(GroundedObservation(
                grounded_depth=grounded_depth,
                masked_depth_raw=raw_depth.copy(),
                raw_depth=raw_depth,
                grounding=grounding,
                segmentation=empty_seg,
                objects=grounding.objects,
                success=True,
                error_message="Grounding fallback: used full depth",
            ))
        timings["depth"] = time.time() - t0

        if not self.keep_all_loaded:
            self._unload_depth_estimator()

        return results

    def unload_all(self) -> None:
        """Unload all models from GPU."""
        self._unload_grounder()
        self._unload_segmenter()
        self._unload_tracker()
        self._unload_depth_estimator()
        logger.info("All pipeline models unloaded")
