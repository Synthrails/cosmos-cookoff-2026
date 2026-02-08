"""
SAM3 Segmenter: Takes an RGB image and bounding boxes from the Qwen grounder,
returns instance segmentation masks for each detected object.

Uses bounding box prompts (not text prompts) for precise segmentation
of objects identified by the grounder.
"""

import gc
import logging
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from utils.device import clear_memory, get_device

from perception.qwen_grounder import DetectedObject

logger = logging.getLogger(__name__)


@dataclass
class SegmentationMask:
    """A single instance segmentation mask with metadata."""
    role: str               # From the DetectedObject
    object_name: str        # From the DetectedObject
    mask: np.ndarray        # Binary mask [H, W], dtype=bool
    bbox: list[float]       # Original bounding box [x1, y1, x2, y2] in pixels
    score: float            # Confidence score from SAM3


@dataclass
class SegmentationResult:
    """Result from the SAM3 segmenter for a single image."""
    masks: list[SegmentationMask] = field(default_factory=list)
    combined_mask: np.ndarray | None = None   # [H, W] int array, 0=bg, 1..N=instance IDs
    success: bool = True
    error_message: str = ""


class SAMSegmenter:
    """Wraps SAM3 to segment objects given bounding box prompts.

    Usage:
        segmenter = SAMSegmenter()
        result = segmenter.segment(image, detected_objects)
        # result.masks: list of per-object binary masks
        # result.combined_mask: merged label map
    """

    def __init__(
        self,
        model_id: str = "facebook/sam3",
        device: str | None = None,
        threshold: float = 0.5,
        mask_threshold: float = 0.5,
    ):
        """Initialize the SAM3 segmenter.

        Args:
            model_id: HuggingFace model identifier.
            device: Device to load model on. None = auto-detect.
            threshold: IoU threshold for post-processing.
            mask_threshold: Mask confidence threshold.
        """
        self.device = device or get_device()
        self.threshold = threshold
        self.mask_threshold = mask_threshold

        logger.info("Loading SAM3 from %s ...", model_id)

        self.processor = Sam3Processor.from_pretrained(model_id)
        self.model = Sam3Model.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        logger.info("SAM3 loaded on %s", self.device)

    def segment(
        self,
        image: Image.Image,
        objects: list[DetectedObject],
    ) -> SegmentationResult:
        """Segment objects in the image using bounding box prompts.

        Passes all bounding boxes to SAM3 in a single forward pass.
        Each box is treated as a positive prompt for instance segmentation.

        Args:
            image: RGB PIL Image.
            objects: List of DetectedObject with pixel-coordinate bboxes.

        Returns:
            SegmentationResult with per-object masks and a combined label map.
        """
        image = image.convert("RGB")
        width, height = image.size

        if not objects:
            logger.warning("No objects to segment")
            return SegmentationResult(
                combined_mask=np.zeros((height, width), dtype=np.int32),
            )

        try:
            masks_list = self._segment_with_boxes(image, objects)

            # Build combined label map: 0=background, 1..N=instance IDs
            combined = np.zeros((height, width), dtype=np.int32)
            for i, seg_mask in enumerate(masks_list):
                combined[seg_mask.mask] = i + 1

            return SegmentationResult(
                masks=masks_list,
                combined_mask=combined,
                success=True,
            )

        except Exception as e:
            logger.error("SAM3 segmentation failed: %s", e)
            return SegmentationResult(
                combined_mask=np.zeros((height, width), dtype=np.int32),
                success=False,
                error_message=str(e),
            )

    def _segment_with_boxes(
        self,
        image: Image.Image,
        objects: list[DetectedObject],
    ) -> list[SegmentationMask]:
        """Run SAM3 with bounding box prompts.

        Processes each box individually to get clean per-object masks,
        reusing the vision encoder embeddings for efficiency.

        SAM3 is text-conditioned (CLIP text encoder), so each box prompt
        must be accompanied by a text description of the object.

        Args:
            image: RGB PIL Image.
            objects: Detected objects with bounding boxes.

        Returns:
            List of SegmentationMask, one per object.
        """
        width, height = image.size
        target_sizes = [(height, width)]

        # Encode the image once (include a dummy text to get pixel_values)
        img_inputs = self.processor(
            images=image, text=["segment"], return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            vision_embeds = self.model.get_vision_features(
                pixel_values=img_inputs.pixel_values
            )

        results = []

        for obj in objects:
            bbox = obj.bbox  # [x_min, y_min, x_max, y_max] in pixel coords

            # Prepare box prompt with text description for SAM3's text encoder
            input_boxes = [[bbox]]
            input_boxes_labels = [[1]]  # 1 = positive box
            text_prompt = f"segment the {obj.object_name}"

            box_inputs = self.processor(
                images=image,
                text=[text_prompt],
                input_boxes=input_boxes,
                input_boxes_labels=input_boxes_labels,
                return_tensors="pt",
            ).to(self.device)

            # Run decoder with cached vision embeddings + text input
            with torch.no_grad():
                outputs = self.model(
                    vision_embeds=vision_embeds,
                    input_ids=box_inputs["input_ids"],
                    attention_mask=box_inputs["attention_mask"],
                    input_boxes=box_inputs.get("input_boxes"),
                    input_boxes_labels=box_inputs.get("input_boxes_labels"),
                )

            # Post-process to get masks at original resolution
            post = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=self.threshold,
                mask_threshold=self.mask_threshold,
                target_sizes=target_sizes,
            )

            if post and len(post[0].get("masks", [])) > 0:
                # Take the best mask (highest score)
                best_idx = post[0]["scores"].argmax().item()
                mask_tensor = post[0]["masks"][best_idx]
                score = post[0]["scores"][best_idx].item()

                mask_np = mask_tensor.cpu().numpy().astype(bool)

                results.append(SegmentationMask(
                    role=obj.role,
                    object_name=obj.object_name,
                    mask=mask_np,
                    bbox=obj.bbox,
                    score=score,
                ))
            else:
                # SAM3 returned no mask for this box — create a rectangular fallback
                logger.warning(
                    "SAM3 returned no mask for '%s' (%s), using box fill",
                    obj.object_name, obj.role,
                )
                mask_np = np.zeros((height, width), dtype=bool)
                x1, y1, x2, y2 = [int(v) for v in obj.bbox]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                mask_np[y1:y2, x1:x2] = True

                results.append(SegmentationMask(
                    role=obj.role,
                    object_name=obj.object_name,
                    mask=mask_np,
                    bbox=obj.bbox,
                    score=0.0,
                ))

        return results

    def unload(self) -> None:
        """Remove model from GPU memory."""
        del self.model
        del self.processor
        self.model = None
        self.processor = None
        clear_memory(self.device)
        gc.collect()
        logger.info("SAM3 unloaded from GPU")
