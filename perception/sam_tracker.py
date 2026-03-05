"""
SAM3 Video Tracker: Propagates segmentation masks across video frames.

Uses Sam3TrackerVideoModel + Sam3TrackerVideoProcessor for mask-conditioned
video tracking.  On keyframes, SAM3 PCS produces masks from grounder bounding
boxes.  Those masks are fed into a tracking session via
``processor.add_inputs_to_inference_session`` so that the tracker can
propagate them to subsequent frames.

Reuses SegmentationMask and SegmentationResult from sam_segmenter.py so
downstream code (depth masking, colorization) works identically.
"""

import gc
import logging

import numpy as np
import torch
from PIL import Image
from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor

from utils.device import clear_memory, get_device, get_model_dtype

from perception.sam_segmenter import SegmentationMask, SegmentationResult

logger = logging.getLogger(__name__)


class SAMTracker:
    """Wraps Sam3TrackerVideoModel for mask-conditioned video segmentation.

    Typical usage (mask-seeded propagation):
        tracker = SAMTracker()
        session = tracker.create_mask_session(h, w)
        tracker.seed_keyframe(session, keyframe_img, pcs_masks)
        for frame in subsequent_frames:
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

        self._dtype = get_model_dtype(self.device)

        logger.info("Loading SAM3 Tracker Video from %s ...", model_id)

        self.processor = Sam3TrackerVideoProcessor.from_pretrained(model_id)
        self.model = Sam3TrackerVideoModel.from_pretrained(
            model_id, torch_dtype=self._dtype,
        )
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        logger.info(
            "SAM3 Tracker Video loaded on %s (dtype=%s)", self.device, self._dtype,
        )

    # ------------------------------------------------------------------
    # Mask-seeded session (preferred: PCS masks → video propagation)
    # ------------------------------------------------------------------

    def create_mask_session(
        self,
        video_height: int = 480,
        video_width: int = 640,
    ):
        """Initialize a video tracking session for mask-based conditioning.

        Objects are registered later via :meth:`seed_keyframe`.

        Args:
            video_height: Height of video frames.
            video_width: Width of video frames.

        Returns:
            Sam3VideoInferenceSession in streaming mode.
        """
        session = self.processor.init_video_session(
            video=None,  # streaming mode
            inference_device=self.device,
            video_storage_device="cpu",
            dtype=self._dtype,
        )
        session.video_height = video_height
        session.video_width = video_width
        return session

    def seed_keyframe(
        self,
        session,
        frame: Image.Image,
        pcs_masks: list[SegmentationMask],
        frame_idx: int = 0,
    ) -> None:
        """Seed a video session with PCS masks on a keyframe.

        Converts PCS masks to the format expected by
        ``processor.add_inputs_to_inference_session`` (no text prompts),
        then runs the video model forward to initialize temporal state.

        Args:
            session: Sam3VideoInferenceSession from :meth:`create_mask_session`.
            frame: Keyframe RGB PIL Image.
            pcs_masks: Masks from SAMSegmenter (PCS with grounder boxes).
            frame_idx: Frame index within the session (usually 0 for a
                fresh session).
        """
        frame = frame.convert("RGB")

        # Store object names on session for later lookup in track_frame
        session._pcs_names = [m.object_name for m in pcs_masks]

        # Convert PCS masks → SAM3 video input format (no text prompts)
        input_masks = []
        obj_ids = []
        for idx, seg_mask in enumerate(pcs_masks):
            mask_tensor = torch.from_numpy(
                seg_mask.mask.astype(np.float32),
            ).unsqueeze(0).to(self.device)  # [1, H, W]
            input_masks.append(mask_tensor)
            obj_ids.append(idx + 1)

        # Process frame to get pixel values and original_size
        inputs = self.processor(images=frame, return_tensors="pt")
        pixel_values = inputs.pixel_values[0].to(self.device)

        # Register masks via the processor (handles all internal plumbing)
        self.processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=frame_idx,
            obj_ids=obj_ids,
            input_masks=input_masks,
            original_size=inputs.original_sizes[0],
        )

        # Process keyframe through the model to initialize temporal state
        with torch.no_grad():
            self.model(
                inference_session=session,
                frame=pixel_values,
                reverse=False,
            )

        logger.info(
            "Seeded keyframe (frame_idx=%d) with %d PCS masks",
            frame_idx, len(pcs_masks),
        )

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

        inputs = self.processor(images=frame, return_tensors="pt")
        pixel_values = inputs.pixel_values[0].to(self.device)

        with torch.no_grad():
            outputs = self.model(
                inference_session=session,
                frame=pixel_values,
                reverse=False,
            )

        # Post-process masks at original resolution
        video_res_masks = self.processor.post_process_masks(
            [outputs.pred_masks],
            original_sizes=inputs.original_sizes,
            binarize=False,
        )[0]  # first (only) image in batch

        # Build SegmentationResult from tracked masks
        fallback_names = getattr(session, "_pcs_names", None)
        masks_list = []

        for i, obj_id in enumerate(session.obj_ids):
            mask_raw = video_res_masks[i]
            mask_np = (mask_raw > 0.0).cpu().numpy()
            if mask_np.ndim == 3:
                mask_np = mask_np[0]  # remove channel dim if present

            # Object name from PCS names (obj_ids start at 1)
            if fallback_names and (obj_id - 1) < len(fallback_names):
                object_name = fallback_names[obj_id - 1]
            else:
                object_name = f"object_{obj_id}"

            ys, xs = np.where(mask_np)
            if len(ys) == 0:
                continue
            bbox = [float(xs.min()), float(ys.min()),
                    float(xs.max()), float(ys.max())]

            # score=1.0 is a placeholder; Sam3TrackerVideoModel does not
            # output per-object confidence scores like Sam3VideoModel does.
            # Masks are already gated by logit > 0.0 and empty-mask checks.
            masks_list.append(SegmentationMask(
                role="Tracked",
                object_name=object_name,
                mask=mask_np,
                bbox=bbox,
                score=1.0,
            ))

        combined = np.zeros((height, width), dtype=np.int32)
        for i, seg_mask in enumerate(masks_list):
            combined[seg_mask.mask] = i + 1

        return SegmentationResult(
            masks=masks_list,
            combined_mask=combined,
            success=True,
        )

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
        logger.info("SAM3 Tracker Video unloaded from GPU")
