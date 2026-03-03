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
from perception.grounder_factory import create_grounder
from perception.qwen_grounder import DetectedObject, GroundingResult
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
        grounder_type: str = "qwen",
        grounder_model_id: str | None = None,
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
        # Deprecated — kept for back-compat; prefer grounder_model_id
        qwen_model_id: str | None = None,
    ):
        """Initialize pipeline configuration.

        Args:
            grounder_type: ``"qwen"`` or ``"cosmos"``.
            grounder_model_id: HuggingFace model ID for the grounder.
                Defaults to the canonical ID for the chosen type.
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
            qwen_model_id: Deprecated alias for *grounder_model_id*.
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

        self._grounder_type = grounder_type
        # Back-compat: qwen_model_id overrides grounder_model_id when set
        self._grounder_model_id = qwen_model_id or grounder_model_id
        self._sam_id = sam_model_id
        self._depth_id = depth_model_id

        self._grounder: object | None = None
        self._segmenter: SAMSegmenter | None = None
        self._depth_estimator: DepthEstimator | None = None
        self._tracker: SAMTracker | None = None

    def _load_grounder(self):
        if self._grounder is None:
            kwargs: dict = {"device": self.device}
            if self._grounder_model_id is not None:
                kwargs["model_id"] = self._grounder_model_id
            self._grounder = create_grounder(self._grounder_type, **kwargs)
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
        role_search_interval: int = 30,
    ) -> list[GroundedObservation]:
        """Process an episode with configurable segmentation strategy.

        When ``segmentation_mode`` is ``"tracking"``, uses an adaptive
        streaming loop:
            - Qwen + SAM3 PCS fire on frame 0
            - Re-fire on mask dropout (tracker loses objects)
            - Re-fire every ``role_search_interval`` frames while key
              roles (Effector, Target) have not yet been found
            - Once both roles are found, only mask dropout triggers Qwen
            - SAM3 Tracker Video propagates masks between re-detections
            - DA3 depth estimated on all frames afterwards

        When ``segmentation_mode`` is ``"per_frame"``, runs Qwen on
        keyframes and SAM3 PCS on every frame (no tracking).

        Args:
            frames: List of RGB PIL Images for the episode.
            task_instruction: Natural language task description.
            keyframe_interval: Re-run Qwen every N frames (per_frame
                mode only). 0 = first frame only.
            reset_on_object_change: Unused (kept for API compatibility).
            role_search_interval: (tracking mode) Re-run Qwen every N
                frames while Effector or Target is missing. Default 30.

        Returns:
            List of GroundedObservation, one per frame.
        """
        if not frames:
            return []

        n = len(frames)
        frames = [f.convert("RGB") for f in frames]
        timings = {}

        if self.segmentation_mode == "tracking":
            return self._process_episode_tracking(
                frames=frames,
                task_instruction=task_instruction,
                role_search_interval=role_search_interval,
                timings=timings,
            )

        # ---------------------------------------------------------------
        # Per-frame mode (no tracker)
        # ---------------------------------------------------------------
        if keyframe_interval <= 0:
            keyframe_indices = [0]
        else:
            keyframe_indices = list(range(0, n, keyframe_interval))

        logger.info(
            "Episode (per_frame): %d frames, %d keyframes (interval=%d)",
            n, len(keyframe_indices), keyframe_interval,
        )

        # Phase 1: Qwen on keyframes
        t0 = time.time()
        grounder = self._load_grounder()
        keyframe_groundings: dict[int, GroundingResult] = {}
        for ki in keyframe_indices:
            grounding = grounder.ground(frames[ki], task_instruction)
            keyframe_groundings[ki] = grounding
            logger.info("Qwen keyframe %d: %d objects", ki, len(grounding.objects))
        timings["qwen"] = time.time() - t0
        if not self.keep_all_loaded:
            self._unload_grounder()

        first_grounding = keyframe_groundings[keyframe_indices[0]]
        if not first_grounding.success or not first_grounding.objects:
            logger.warning("First keyframe grounding failed, falling back to depth")
            return self._fallback_episode_depth_only(frames, first_grounding, timings)

        # Phase 2: SAM3 PCS on every frame
        t0 = time.time()
        segmenter = self._load_segmenter()
        sorted_keyframes = sorted(keyframe_groundings.keys())
        segmentations: list[SegmentationResult] = []
        for i, frame in enumerate(frames):
            grounding_ki = sorted_keyframes[0]
            for ki in sorted_keyframes:
                if ki <= i:
                    grounding_ki = ki
                else:
                    break
            gr = keyframe_groundings[grounding_ki]
            objects = gr.objects if gr.success else []
            if objects:
                seg = segmenter.segment(frame, objects)
            else:
                h, w = frame.height, frame.width
                seg = SegmentationResult(
                    combined_mask=np.zeros((h, w), dtype=np.int32),
                )
            segmentations.append(seg)
        timings["sam_pcs"] = time.time() - t0
        if not self.keep_all_loaded:
            self._unload_segmenter()

        # Phase 3: Depth on all frames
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

        # Phase 4: Combine
        results = []
        for i, (frame, seg, raw_depth) in enumerate(zip(frames, segmentations, depths)):
            h, w = frame.height, frame.width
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
                masked_depth, colormap=self.depth_colormap,
                vmin=self.depth_vmin, vmax=self.depth_vmax,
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

    # ------------------------------------------------------------------
    # Tracking mode: adaptive streaming loop
    # ------------------------------------------------------------------

    def _process_episode_tracking(
        self,
        frames: list[Image.Image],
        task_instruction: str,
        role_search_interval: int,
        timings: dict[str, float],
    ) -> list[GroundedObservation]:
        """Tracking mode with adaptive Qwen+PCS re-detection.

        Runs Qwen, PCS segmenter, and tracker co-resident in memory.
        Re-detects (Qwen+PCS) on frame 0, when the tracker loses masks,
        or every ``role_search_interval`` frames while Effector or Target
        has not yet been found.  Once both roles are detected, scheduled
        re-detection stops and only mask dropout triggers Qwen.
        """
        n = len(frames)

        logger.info(
            "Episode (tracking/adaptive): %d frames, role_search_interval=%d",
            n, role_search_interval,
        )

        # Load all three models (co-resident during tracking phase)
        grounder = self._load_grounder()
        segmenter = self._load_segmenter()
        tracker = self._load_tracker()

        segmentations: list[SegmentationResult] = []
        keyframe_groundings: dict[int, GroundingResult] = {}
        sorted_keyframes: list[int] = []

        expected_mask_count = 0
        frames_since_last_qwen = 0
        has_effector = False
        has_target = False
        session = None
        qwen_calls = 0

        # Per-component timing accumulators
        total_qwen_time = 0.0
        total_pcs_time = 0.0
        total_tracker_time = 0.0
        total_seed_time = 0.0

        t0 = time.time()

        for i in range(n):
            frame = frames[i]
            h, w = frame.height, frame.width

            if i == 0:
                # Always run Qwen+PCS on first frame
                need_redetect = True
            else:
                # Track this frame, then check for re-detection triggers
                t_track = time.time()
                result = tracker.track_frame(session, frame)
                total_tracker_time += time.time() - t_track
                tracked_mask_count = len(result.masks)

                need_redetect = False
                if tracked_mask_count < expected_mask_count:
                    logger.info(
                        "Frame %d: mask dropout %d→%d, triggering re-detection",
                        i, expected_mask_count, tracked_mask_count,
                    )
                    need_redetect = True
                missing_roles = (not has_effector) or (not has_target)
                if missing_roles and frames_since_last_qwen >= role_search_interval:
                    logger.info(
                        "Frame %d: role search (%d frames since last Qwen, "
                        "effector=%s target=%s)",
                        i, frames_since_last_qwen, has_effector, has_target,
                    )
                    need_redetect = True

            if need_redetect:
                # Run Qwen grounding
                t_qwen = time.time()
                grounding = grounder.ground(frame, task_instruction)
                total_qwen_time += time.time() - t_qwen
                keyframe_groundings[i] = grounding
                sorted_keyframes.append(i)
                qwen_calls += 1

                objects = grounding.objects if grounding.success else []

                had_all_roles = has_effector and has_target
                if not has_effector and any(obj.role == "Effector" for obj in objects):
                    has_effector = True
                    logger.info("Frame %d: Effector found", i)
                if not has_target and any(obj.role == "Target" for obj in objects):
                    has_target = True
                    logger.info("Frame %d: Target found", i)
                if not had_all_roles and has_effector and has_target:
                    logger.info(
                        "Frame %d: all key roles found — role search disabled", i,
                    )

                # Run SAM3 PCS segmentation
                t_pcs = time.time()
                if objects:
                    seg = segmenter.segment(frame, objects)
                else:
                    seg = SegmentationResult(
                        combined_mask=np.zeros((h, w), dtype=np.int32),
                    )
                total_pcs_time += time.time() - t_pcs

                logger.info(
                    "Qwen+PCS frame %d: %d objects, %d masks",
                    i, len(objects), len(seg.masks),
                )

                # Create new tracker session seeded with PCS masks
                t_seed = time.time()
                session = tracker.create_mask_session(
                    video_height=h, video_width=w,
                )
                if seg.masks:
                    tracker.seed_keyframe(session, frame, seg.masks)
                total_seed_time += time.time() - t_seed

                expected_mask_count = len(seg.masks)
                frames_since_last_qwen = 0
                segmentations.append(seg)
            else:
                # Use tracked result
                frames_since_last_qwen += 1
                segmentations.append(result)

        timings["qwen_pcs_tracking"] = time.time() - t0
        timings["qwen"] = total_qwen_time
        timings["sam_pcs"] = total_pcs_time
        timings["sam_tracker"] = total_tracker_time
        timings["sam_seed"] = total_seed_time
        n_tracked = n - qwen_calls
        logger.info(
            "Adaptive tracking: %.1fs, %d Qwen calls over %d frames",
            timings["qwen_pcs_tracking"], qwen_calls, n,
        )
        logger.info(
            "  Qwen: %.1fs total (%.2fs/call, %d calls) | "
            "SAM PCS: %.1fs total (%.2fs/call) | "
            "SAM Tracker: %.1fs total (%.3fs/frame, %d frames) | "
            "Seed: %.1fs total",
            total_qwen_time, total_qwen_time / max(qwen_calls, 1), qwen_calls,
            total_pcs_time, total_pcs_time / max(qwen_calls, 1),
            total_tracker_time, total_tracker_time / max(n_tracked, 1), n_tracked,
            total_seed_time,
        )

        # Unload tracking-phase models
        if not self.keep_all_loaded:
            self._unload_grounder()
            self._unload_segmenter()
            self._unload_tracker()

        # Check that we got at least one successful grounding
        if not sorted_keyframes:
            first_grounding = GroundingResult(objects=[], success=False)
            logger.warning("No successful Qwen groundings, falling back to depth-only")
            return self._fallback_episode_depth_only(frames, first_grounding, timings)

        # --- Depth on all frames ---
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

        # --- Combine ---
        results = []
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
                masked_depth, colormap=self.depth_colormap,
                vmin=self.depth_vmin, vmax=self.depth_vmax,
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
            "Episode complete: %d frames, %d Qwen re-detections, timings: %s",
            n, qwen_calls, {k: f"{v:.1f}s" for k, v in timings.items()},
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
