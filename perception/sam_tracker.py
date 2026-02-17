"""
SAM3 Video Tracker: Propagates segmentation masks across video frames.

Uses Sam3VideoModel + Sam3VideoProcessor for efficient per-frame tracking.
Supports mask-prompted initialization: SAM3 per-frame produces high-quality
masks on keyframes (from Qwen bounding boxes), then SAM3 Video propagates
those masks to subsequent frames.

Qwen3-VL + SAM3 per-frame run on keyframes only; SAM3 Video propagates
masks between keyframes using the tracker's temporal model.

Reuses SegmentationMask and SegmentationResult from sam_segmenter.py so
downstream code (depth masking, colorization) works identically.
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
    """Wraps Sam3VideoModel for mask-prompted video segmentation.

    Preferred usage (mask-prompted — more accurate):
        tracker = SAMTracker()
        session = tracker.create_session_with_masks(first_frame, sam_masks)
        for frame in subsequent_frames:
            result = tracker.track_frame(session, frame)

    Legacy usage (text-prompted):
        tracker = SAMTracker()
        session = tracker.create_session(["soda can", "box"])
        for frame in frames:
            result = tracker.track_frame(session, frame)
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

        # Mask-based session: obj_id → object name (set by create_session_with_masks)
        self._obj_id_to_name: dict[int, str] = {}

        logger.info("SAM3 Video loaded on %s", self.device)

    def create_session(
        self,
        object_names: list[str],
        video_height: int = 480,
        video_width: int = 640,
    ):
        """Initialize a video tracking session with text prompts (legacy).

        Prefer create_session_with_masks() for better accuracy.

        Args:
            object_names: Names of objects to track (e.g. ["soda can", "box"]).
            video_height: Height of video frames.
            video_width: Width of video frames.

        Returns:
            Sam3VideoInferenceSession ready for frame-by-frame tracking.
        """
        self._obj_id_to_name = {}  # Clear mask-based mapping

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
            "Text-prompted session created: %d objects (%s)",
            len(object_names), ", ".join(object_names),
        )
        return session

    def create_session_with_masks(
        self,
        first_frame: Image.Image,
        masks: list[SegmentationMask],
        video_height: int = 480,
        video_width: int = 640,
    ):
        """Initialize a tracking session from SAM3 per-frame masks.

        This bypasses SAM3 Video's text-based detection on the first frame
        and instead injects high-quality masks from the per-frame SAM3
        segmenter (which uses bounding box + text prompts from Qwen).

        The tracker then propagates these masks to subsequent frames.
        Text prompts are still registered for detection on later frames
        (detection-tracking fusion).

        Args:
            first_frame: RGB PIL Image of the first frame.
            masks: SegmentationMask objects from SAM3 per-frame segmenter.
            video_height: Height of video frames.
            video_width: Width of video frames.

        Returns:
            Sam3VideoInferenceSession with masks encoded in memory.
        """
        session = self.processor.init_video_session(
            video=None,  # streaming mode
            inference_device=self.device,
            video_storage_device="cpu",
            dtype=torch.bfloat16,
        )
        session.video_height = video_height
        session.video_width = video_width

        # Register text prompts (needed for detection on subsequent frames
        # and for prompt_to_obj_ids mapping in postprocessing)
        for mask in masks:
            session = self.processor.add_text_prompt(session, text=mask.object_name)

        # Process first frame to compute and cache vision features
        first_frame = first_frame.convert("RGB")
        inputs = self.processor(images=first_frame, return_tensors="pt")
        pixel_values = inputs.pixel_values[0].to(self.device)

        # Add frame to session storage
        frame_idx = session.add_new_frame(pixel_values)

        # Compute vision features (replicating what _det_track_one_frame does)
        with torch.no_grad():
            pixel_values_batch = session.get_frame(frame_idx).unsqueeze(0)
            vision_embeds = self.model.detector_model.get_vision_features(
                pixel_values=pixel_values_batch,
            )
            vision_feats, vision_pos_embeds = (
                self.model.get_vision_features_for_tracker(vision_embeds=vision_embeds)
            )
            session.cache.cache_vision_features(
                frame_idx,
                {"vision_feats": vision_feats, "vision_pos_embeds": vision_pos_embeds},
            )

        # Register objects and inject our masks
        obj_ids = list(range(len(masks)))
        self._obj_id_to_name = {}
        mask_tensors = []

        # Get the model's init_trk_keep_alive value for hotstart heuristics
        init_keep_alive = getattr(self.model, "init_trk_keep_alive", 5)

        for obj_id, seg_mask in enumerate(masks):
            self._obj_id_to_name[obj_id] = seg_mask.object_name
            # Link object to its text prompt
            prompt_id = session.add_prompt(seg_mask.object_name)  # returns existing ID
            session.obj_id_to_prompt_id[obj_id] = prompt_id
            session.obj_id_to_score[obj_id] = seg_mask.score
            session.obj_first_frame_idx[obj_id] = frame_idx
            # Initialize tracking metadata (needed by _process_hotstart)
            session.trk_keep_alive[obj_id] = init_keep_alive

            mask_tensor = torch.from_numpy(seg_mask.mask.astype(np.float32))
            mask_tensors.append(mask_tensor)

        if mask_tensors:
            with torch.no_grad():
                stacked = torch.stack(mask_tensors).to(self.device)  # [N, H, W]
                self.model._tracker_add_new_objects(
                    inference_session=session,
                    frame_idx=frame_idx,
                    new_obj_ids=obj_ids,
                    new_obj_masks=stacked,
                    reverse=False,
                )

        session.max_obj_id = max(obj_ids) if obj_ids else -1

        logger.info(
            "Mask-prompted session created: %d objects (%s)",
            len(masks), ", ".join(m.object_name for m in masks),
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

        Uses _obj_id_to_name (from mask-based sessions) when available,
        otherwise falls back to prompt_to_obj_ids from the session.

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

        # Build name lookup: prefer stored mask-based mapping, fall back to prompts
        if self._obj_id_to_name:
            obj_id_to_name = self._obj_id_to_name
        else:
            prompt_to_obj_ids = processed.get("prompt_to_obj_ids", {})
            obj_id_to_name = {}
            for prompt_text, oids in prompt_to_obj_ids.items():
                for oid in oids:
                    obj_id_to_name[oid] = prompt_text

        for i in range(len(masks_tensor)):
            score = scores_tensor[i].item()
            if score < self.score_threshold:
                continue

            mask_np = masks_tensor[i].cpu().numpy().astype(bool)
            obj_id = object_ids[i].item()
            object_name = obj_id_to_name.get(obj_id, f"object_{obj_id}")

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
        initial_masks: list[SegmentationMask],
        keyframe_interval: int = 30,
        redetection_masks_by_frame: dict[int, list[SegmentationMask]] | None = None,
        reset_on_object_change: bool = True,
    ) -> list[SegmentationResult]:
        """Track objects across an episode using mask-based initialization.

        On keyframes, uses high-quality SAM3 per-frame masks (from Qwen
        bounding boxes) to initialize/reset the tracking session. Between
        keyframes, propagates masks using SAM3 Video's temporal model.

        Args:
            frames: List of RGB PIL Images (one per frame).
            initial_masks: SegmentationMask objects from SAM3 per-frame
                segmenter for the first frame.
            keyframe_interval: Frames between re-detection keyframes.
            redetection_masks_by_frame: Optional dict mapping frame_index
                to re-detected SegmentationMask list (from SAM3 per-frame
                on Qwen keyframe re-grounding).
            reset_on_object_change: If True, reset session when re-detected
                objects differ from current tracking objects.

        Returns:
            List of SegmentationResult, one per frame.
        """
        if not frames:
            return []

        if redetection_masks_by_frame is None:
            redetection_masks_by_frame = {}

        h, w = frames[0].height, frames[0].width

        # Initialize from first frame's SAM3 masks
        session = self.create_session_with_masks(
            frames[0], initial_masks, video_height=h, video_width=w,
        )

        # First frame: use the original SAM3 per-frame masks directly
        results = [self._masks_to_result(initial_masks, h, w)]

        for i in range(1, len(frames)):
            # Check for keyframe with mask redetection
            if i in redetection_masks_by_frame:
                new_masks = redetection_masks_by_frame[i]
                if reset_on_object_change:
                    new_names = sorted(m.object_name for m in new_masks)
                    current_names = sorted(self._obj_id_to_name.values())
                    if new_names != current_names:
                        logger.info(
                            "Frame %d: objects changed (%s -> %s), resetting session",
                            i, current_names, new_names,
                        )
                        session = self.create_session_with_masks(
                            frames[i], new_masks, video_height=h, video_width=w,
                        )
                        results.append(self._masks_to_result(new_masks, h, w))
                        continue

            result = self.track_frame(session, frames[i])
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

    @staticmethod
    def _masks_to_result(
        masks: list[SegmentationMask],
        height: int,
        width: int,
    ) -> SegmentationResult:
        """Convert a list of SegmentationMask to a SegmentationResult."""
        combined = np.zeros((height, width), dtype=np.int32)
        for i, m in enumerate(masks):
            combined[m.mask] = i + 1
        return SegmentationResult(
            masks=list(masks),
            combined_mask=combined,
            success=True,
        )

    def unload(self) -> None:
        """Remove model from GPU memory."""
        del self.model
        del self.processor
        self.model = None
        self.processor = None
        clear_memory(self.device)
        gc.collect()
        logger.info("SAM3 Video unloaded from GPU")
