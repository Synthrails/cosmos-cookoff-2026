"""
SAM3 Video Tracker: Streams text-prompted segmentation masks across video frames.

Uses Sam3VideoModel + Sam3VideoProcessor for efficient per-frame tracking.
Qwen3-VL runs on keyframes only; SAM3 Video propagates masks between keyframes.

Reuses SegmentationMask and SegmentationResult from sam_segmenter.py so downstream
code (depth masking, colorization) works identically.
"""

import gc
import logging

import numpy as np
import torch
from PIL import Image
from transformers import Sam3VideoModel, Sam3VideoProcessor

from utils.device import clear_memory, get_device

from perception.sam_segmenter import SegmentationMask, SegmentationResult

logger = logging.getLogger(__name__)


class SAMTracker:
    """Wraps Sam3VideoModel for streaming text-prompted video segmentation.

    Usage:
        tracker = SAMTracker()
        session = tracker.create_session(["soda can", "box"])
        for frame in frames:
            result = tracker.track_frame(session, frame)
            # result is a SegmentationResult (same as SAMSegmenter output)
    """

    def __init__(
        self,
        model_id: str = "facebook/sam3",
        device: str | None = None,
        score_threshold: float = 0.3,
    ):
        self.device = device or get_device()
        self.score_threshold = score_threshold

        logger.info("Loading SAM3 Video from %s ...", model_id)

        self.processor = Sam3VideoProcessor.from_pretrained(model_id)
        self.model = Sam3VideoModel.from_pretrained(
            model_id, torch_dtype=torch.bfloat16,
        )
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        logger.info("SAM3 Video loaded on %s", self.device)

    def create_session(
        self,
        object_names: list[str],
        video_height: int = 480,
        video_width: int = 640,
    ):
        """Initialize a video tracking session with text prompts.

        Args:
            object_names: Names of objects to track (e.g. ["soda can", "box"]).
            video_height: Height of video frames.
            video_width: Width of video frames.

        Returns:
            Sam3VideoInferenceSession ready for frame-by-frame tracking.
        """
        session = self.processor.init_video_session(
            video=None,  # streaming mode
            inference_device=self.device,
            video_storage_device="cpu",
            dtype=torch.bfloat16,
        )
        # Set video dimensions for streaming mode
        session.video_height = video_height
        session.video_width = video_width

        # Add a text prompt per object
        for name in object_names:
            session = self.processor.add_text_prompt(session, text=name)

        logger.info(
            "Tracking session created: %d objects (%s)",
            len(object_names), ", ".join(object_names),
        )
        return session

    def track_frame(
        self,
        session,
        frame: Image.Image,
    ) -> SegmentationResult:
        """Process one frame through the tracker.

        Args:
            session: Active Sam3VideoInferenceSession.
            frame: RGB PIL Image.

        Returns:
            SegmentationResult with per-object masks.
        """
        frame = frame.convert("RGB")
        width, height = frame.size

        # Process frame through processor to get pixel values
        inputs = self.processor(
            images=frame,
            return_tensors="pt",
        )
        pixel_values = inputs.pixel_values[0].to(self.device)
        original_sizes = inputs.original_sizes

        # Run model forward (streaming mode)
        with torch.no_grad():
            outputs = self.model(
                inference_session=session,
                frame=pixel_values,
                reverse=False,
            )

        # Post-process to get masks at original resolution
        processed = self.processor.postprocess_outputs(
            session,
            outputs,
            original_sizes=original_sizes,
        )

        return self._to_segmentation_result(processed, height, width, session)

    def _to_segmentation_result(
        self,
        processed: dict,
        height: int,
        width: int,
        session,
    ) -> SegmentationResult:
        """Convert postprocessed tracker output to SegmentationResult.

        Args:
            processed: Dict with 'masks', 'scores', 'object_ids', 'prompt_to_obj_ids'.
            height: Original image height.
            width: Original image width.
            session: The inference session (for prompt name lookup).

        Returns:
            SegmentationResult matching the SAMSegmenter output format.
        """
        masks_list = []

        if "masks" not in processed or len(processed["masks"]) == 0:
            return SegmentationResult(
                combined_mask=np.zeros((height, width), dtype=np.int32),
            )

        masks_tensor = processed["masks"]       # [N, H, W] bool
        scores_tensor = processed["scores"]      # [N]
        object_ids = processed["object_ids"]     # [N]

        # Build reverse mapping: obj_id -> prompt text
        prompt_to_obj_ids = processed.get("prompt_to_obj_ids", {})
        obj_id_to_prompt = {}
        for prompt_text, obj_ids in prompt_to_obj_ids.items():
            for oid in obj_ids:
                obj_id_to_prompt[oid] = prompt_text

        for i in range(len(masks_tensor)):
            score = scores_tensor[i].item()
            if score < self.score_threshold:
                continue

            mask_np = masks_tensor[i].cpu().numpy().astype(bool)
            obj_id = object_ids[i].item()
            object_name = obj_id_to_prompt.get(obj_id, f"object_{obj_id}")

            # Compute bounding box from mask
            ys, xs = np.where(mask_np)
            if len(ys) == 0:
                continue
            bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]

            masks_list.append(SegmentationMask(
                role="Tracked",
                object_name=object_name,
                mask=mask_np,
                bbox=bbox,
                score=score,
            ))

        # Build combined label map
        combined = np.zeros((height, width), dtype=np.int32)
        for i, seg_mask in enumerate(masks_list):
            combined[seg_mask.mask] = i + 1

        return SegmentationResult(
            masks=masks_list,
            combined_mask=combined,
            success=True,
        )

    def track_episode(
        self,
        frames: list[Image.Image],
        initial_objects: list[str],
        keyframe_interval: int = 30,
        redetection_objects_by_frame: dict[int, list[str]] | None = None,
        reset_on_object_change: bool = True,
    ) -> list[SegmentationResult]:
        """Track objects across an entire episode.

        Creates a session from initial_objects, then tracks each frame.
        At keyframe boundaries, if new object names are provided via
        redetection_objects_by_frame and they differ from current objects,
        the session is reset with the new objects.

        Args:
            frames: List of RGB PIL Images (one per frame).
            initial_objects: Object names from first keyframe grounding.
            keyframe_interval: Frames between re-detection keyframes.
            redetection_objects_by_frame: Optional dict mapping frame_index
                to re-detected object names (from Qwen keyframe grounding).
            reset_on_object_change: If True, reset session when re-detected
                objects differ from current tracking objects.

        Returns:
            List of SegmentationResult, one per frame.
        """
        if not frames:
            return []

        if redetection_objects_by_frame is None:
            redetection_objects_by_frame = {}

        h, w = frames[0].height, frames[0].width
        current_objects = list(initial_objects)
        session = self.create_session(current_objects, video_height=h, video_width=w)

        results = []
        for i, frame in enumerate(frames):
            # Check if this is a re-detection keyframe with new objects
            if i in redetection_objects_by_frame and i > 0:
                new_objects = redetection_objects_by_frame[i]
                if reset_on_object_change and set(new_objects) != set(current_objects):
                    logger.info(
                        "Frame %d: objects changed (%s -> %s), resetting session",
                        i, current_objects, new_objects,
                    )
                    current_objects = list(new_objects)
                    session = self.create_session(
                        current_objects, video_height=h, video_width=w,
                    )

            result = self.track_frame(session, frame)
            results.append(result)

            if (i + 1) % 100 == 0:
                logger.info(
                    "Tracked %d/%d frames, %d masks on latest",
                    i + 1, len(frames), len(result.masks),
                )

        logger.info(
            "Episode tracking complete: %d frames, avg %.1f masks/frame",
            len(results),
            sum(len(r.masks) for r in results) / max(len(results), 1),
        )
        return results

    def unload(self) -> None:
        """Remove model from GPU memory."""
        del self.model
        del self.processor
        self.model = None
        self.processor = None
        clear_memory(self.device)
        gc.collect()
        logger.info("SAM3 Video unloaded from GPU")
