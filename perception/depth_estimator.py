"""
Depth Pro Estimator: Takes an RGB image and returns metric depth in meters
as a float32 numpy array of shape [H, W].

Uses Apple's DepthPro-hf model via HuggingFace transformers.
"""

import gc
import logging

import numpy as np
import torch
from PIL import Image
from transformers import DepthProForDepthEstimation, DepthProImageProcessor

from utils.device import clear_memory, get_device

logger = logging.getLogger(__name__)


class DepthEstimator:
    """Wraps Depth Pro to estimate metric depth from a single RGB image.

    Usage:
        estimator = DepthEstimator()
        depth = estimator.estimate(image)
        # depth: np.ndarray [H, W], float32, values in meters
    """

    def __init__(
        self,
        model_id: str = "apple/DepthPro-hf",
        device: str | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        """Initialize the Depth Pro estimator.

        Args:
            model_id: HuggingFace model identifier.
            device: Device to load model on. None = auto-detect.
            dtype: Model precision. Depth Pro works best with float32.
        """
        self.device = device or get_device()
        self.dtype = dtype

        logger.info("Loading Depth Pro from %s ...", model_id)

        self.processor = DepthProImageProcessor.from_pretrained(model_id)
        self.model = DepthProForDepthEstimation.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
        )
        self.model.to(self.device)
        self.model.eval()
        self.model.requires_grad_(False)

        logger.info("Depth Pro loaded on %s (%s)", self.device, self.dtype)

    def estimate(self, image: Image.Image) -> np.ndarray:
        """Estimate metric depth for a single RGB image.

        Args:
            image: RGB PIL Image.

        Returns:
            Depth map as float32 numpy array [H, W], values in meters.
            NaN/inf values are clipped to [0, max_valid_depth].
        """
        image = image.convert("RGB")
        original_size = (image.height, image.width)

        inputs = self.processor(
            images=image,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        # Post-process to original resolution
        post = self.processor.post_process_depth_estimation(
            outputs,
            target_sizes=[original_size],
        )

        depth = post[0]["predicted_depth"].cpu().numpy().astype(np.float32)

        # Clean up NaN/inf values
        valid_mask = np.isfinite(depth)
        if not valid_mask.all():
            n_bad = (~valid_mask).sum()
            logger.warning(
                "Depth map has %d non-finite values (%.1f%%), clipping",
                n_bad, 100.0 * n_bad / depth.size,
            )
            if valid_mask.any():
                max_valid = depth[valid_mask].max()
                depth = np.where(valid_mask, depth, max_valid)
            else:
                depth = np.ones_like(depth)

        # Clip negative depths to zero
        depth = np.clip(depth, 0.0, None)

        return depth

    def unload(self) -> None:
        """Remove model from GPU memory."""
        del self.model
        del self.processor
        self.model = None
        self.processor = None
        clear_memory(self.device)
        gc.collect()
        logger.info("Depth Pro unloaded from GPU")
