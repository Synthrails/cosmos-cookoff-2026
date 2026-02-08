"""
Full Grounding Pipeline: Chains Qwen3-VL → SAM3 → Depth Pro to produce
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
    """Chains Qwen3-VL → SAM3 → Depth Pro to produce grounded observations.

    Manages GPU memory by loading/unloading models sequentially.

    Usage:
        pipeline = GroundingPipeline()
        result = pipeline.process(image, "Pick up the soda can")
        grounded_obs = result.grounded_depth  # [H, W, 3] uint8
    """

    def __init__(
        self,
        qwen_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
        sam_model_id: str = "facebook/sam3",
        depth_model_id: str = "apple/DepthPro-hf",
        device: str | None = None,
        depth_colormap: str = "turbo",
        depth_vmin: float | None = None,
        depth_vmax: float | None = None,
        keep_all_loaded: bool = False,
    ):
        """Initialize pipeline configuration.

        Args:
            qwen_model_id: Qwen3-VL model identifier.
            sam_model_id: SAM3 model identifier.
            depth_model_id: Depth Pro model identifier.
            device: Device for inference. None = auto-detect.
            depth_colormap: Colormap for depth visualization.
            depth_vmin: Fixed min depth (meters). None=auto.
            depth_vmax: Fixed max depth (meters). None=auto.
            keep_all_loaded: If True, keep all models on GPU (needs ~40GB).
                If False, load/unload sequentially (fits on 24GB).
        """
        self.device = device or get_device()
        self.depth_colormap = depth_colormap
        self.depth_vmin = depth_vmin
        self.depth_vmax = depth_vmax
        self.keep_all_loaded = keep_all_loaded

        self._qwen_id = qwen_model_id
        self._sam_id = sam_model_id
        self._depth_id = depth_model_id

        self._grounder: QwenGrounder | None = None
        self._segmenter: SAMSegmenter | None = None
        self._depth_estimator: DepthEstimator | None = None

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

    def process(
        self,
        image: Image.Image,
        task_instruction: str,
    ) -> GroundedObservation:
        """Run the full grounding pipeline on a single image.

        Steps:
            1. Qwen3-VL: image + instruction → bounding boxes
            2. SAM3: image + boxes → instance masks
            3. Depth Pro: image → metric depth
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
        timings["qwen"] = time.time() - t0
        logger.info(
            "Qwen: %d objects in %.1fs", len(grounding.objects), timings["qwen"],
        )

        if not self.keep_all_loaded:
            self._unload_grounder()

        if not grounding.success or not grounding.objects:
            logger.warning("Qwen grounding failed or empty, using full-image fallback")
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

        # --- Step 3: Depth Pro estimation ---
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

    def unload_all(self) -> None:
        """Unload all models from GPU."""
        self._unload_grounder()
        self._unload_segmenter()
        self._unload_depth_estimator()
        logger.info("All pipeline models unloaded")
