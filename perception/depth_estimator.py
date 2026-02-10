"""
Depth Estimator: Takes an RGB image and returns a relative depth map
as a float32 numpy array of shape [H, W].

Uses Depth Anything 3 (DA3) via the depth_anything_3 package.
"""

import gc
import logging

import numpy as np
import torch
from PIL import Image

from utils.device import clear_memory, get_device

logger = logging.getLogger(__name__)


class DepthEstimator:
    """Estimates depth from a single RGB image using Depth Anything 3.

    Usage:
        estimator = DepthEstimator()
        depth = estimator.estimate(image)
        # depth: np.ndarray [H, W], float32, relative depth
    """

    def __init__(
        self,
        model_id: str = "depth-anything/DA3-BASE",
        device: str | None = None,
    ):
        """Initialize the DA3 depth estimator.

        Args:
            model_id: HuggingFace model identifier.
                Options: "depth-anything/DA3-BASE" (120M),
                         "depth-anything/DA3-LARGE" (350M),
                         "depth-anything/DA3-GIANT" (1.15B).
            device: Device to load model on. None = auto-detect.
        """
        from depth_anything_3.api import DepthAnything3

        self.device = device or get_device()
        self._model_id = model_id

        logger.info("Loading Depth Anything 3 from %s ...", model_id)

        self.model = DepthAnything3.from_pretrained(model_id)
        self.model.to(device=torch.device(self.device))
        self.model.eval()

        logger.info("DA3 loaded on %s", self.device)

    def estimate(self, image: Image.Image) -> np.ndarray:
        """Estimate depth for a single RGB image.

        Args:
            image: RGB PIL Image.

        Returns:
            Depth map as float32 numpy array [H, W], relative depth values.
        """
        image = image.convert("RGB")
        original_h, original_w = image.height, image.width

        prediction = self.model.inference([image])
        depth = prediction.depth[0]  # [H, W] float32 relative depth

        if isinstance(depth, torch.Tensor):
            depth = depth.cpu().numpy()
        depth = depth.astype(np.float32)

        # DA3 may resize internally; resize back to original resolution
        if depth.shape != (original_h, original_w):
            depth_pil = Image.fromarray(depth, mode="F")
            depth_pil = depth_pil.resize((original_w, original_h), Image.BILINEAR)
            depth = np.array(depth_pil, dtype=np.float32)

        # Clean up NaN/inf values
        valid_mask = np.isfinite(depth)
        if not valid_mask.all():
            n_bad = (~valid_mask).sum()
            logger.warning(
                "DA3 depth has %d non-finite values (%.1f%%), clipping",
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
        self.model = None
        clear_memory(self.device)
        gc.collect()
        logger.info("%s unloaded from GPU", self._model_id)
