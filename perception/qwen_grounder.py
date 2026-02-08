"""
Qwen3-VL Grounder: Takes an RGB image + task instruction and returns
bounding boxes of task-relevant objects with semantic roles.

Outputs bounding boxes in pixel coordinates [x_min, y_min, x_max, y_max]
for: Effector (robot arm/gripper), Target (object to manipulate),
Receptacle (destination), and Obstacle (things to avoid).
"""

import json
import logging
import re
from dataclasses import dataclass, field

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from utils.device import clear_memory, get_device

logger = logging.getLogger(__name__)

# Qwen3-VL outputs bounding boxes in a 0-1000 normalized coordinate system
QWEN_COORD_SCALE = 1000


@dataclass
class DetectedObject:
    """A single detected object with its role, name, and bounding box."""
    role: str               # Effector, Target, Receptacle, Obstacle
    object_name: str        # Human-readable name (e.g., "soda can")
    bbox: list[float]       # [x_min, y_min, x_max, y_max] in pixel coords


@dataclass
class GroundingResult:
    """Result from the Qwen3-VL grounder for a single image."""
    objects: list[DetectedObject] = field(default_factory=list)
    raw_response: str = ""
    success: bool = True
    error_message: str = ""


def build_grounding_prompt(task_instruction: str) -> str:
    """Build the prompt that asks Qwen3-VL to identify task-relevant objects.

    Args:
        task_instruction: Natural language task description,
            e.g. "Pick up soda can and place it in the box"

    Returns:
        Formatted prompt string.
    """
    return f"""Analyze this image for the robotic manipulation task: '{task_instruction}'.

Identify ALL task-relevant objects visible in the image. Classify each with exactly one role:

1. **Effector**: The robot arm, gripper, or end-effector. There may be two if bimanual. Always include every visible robot arm/gripper.
2. **Target**: The object being manipulated (picked up, moved, pushed, etc.).
3. **Receptacle**: The destination where the target should be placed, inserted, or moved to (e.g., a box, bin, shelf, tray). Only include if the task mentions a destination.

Rules:
- Each object gets exactly ONE role.
- Use simple object names (1-3 words).
- Provide a tight bounding box around each object.
- If you see two robot arms, list each as a separate Effector.
- Only list objects you can actually see in the image.
- Do NOT list obstacles or background objects unrelated to the task.

Return ONLY a JSON array. No other text. Example format:
```json
[
  {{"role": "Effector", "object_name": "left gripper", "bounding_box": [x_min, y_min, x_max, y_max]}},
  {{"role": "Effector", "object_name": "right gripper", "bounding_box": [x_min, y_min, x_max, y_max]}},
  {{"role": "Target", "object_name": "soda can", "bounding_box": [x_min, y_min, x_max, y_max]}},
  {{"role": "Receptacle", "object_name": "box", "bounding_box": [x_min, y_min, x_max, y_max]}}
]
```"""


def parse_qwen_response(raw_text: str, image_width: int, image_height: int) -> list[DetectedObject]:
    """Parse Qwen3-VL's JSON response and convert boxes to pixel coordinates.

    Qwen3-VL outputs bounding boxes in a 0-1000 normalized coordinate system.
    This function converts them to absolute pixel coordinates.

    Args:
        raw_text: Raw text output from Qwen3-VL.
        image_width: Width of the input image in pixels.
        image_height: Height of the input image in pixels.

    Returns:
        List of DetectedObject with pixel-coordinate bounding boxes.
    """
    # Strip markdown code fences if present
    cleaned = raw_text.strip()
    cleaned = re.sub(r"```json\s*", "", cleaned)
    cleaned = re.sub(r"```\s*$", "", cleaned)
    cleaned = cleaned.strip()

    # Try to extract JSON array from the response
    # Sometimes the model wraps it in extra text
    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)

    data = json.loads(cleaned)
    if not isinstance(data, list):
        raise ValueError(f"Expected JSON array, got {type(data)}")

    objects = []
    for item in data:
        role = item.get("role", "Unknown")
        name = item.get("object_name", "unknown")
        bbox_raw = item.get("bounding_box", [])

        if len(bbox_raw) != 4:
            logger.warning("Skipping object '%s' with invalid bbox: %s", name, bbox_raw)
            continue

        # Convert from 0-1000 scale to pixel coordinates
        x_min = (bbox_raw[0] / QWEN_COORD_SCALE) * image_width
        y_min = (bbox_raw[1] / QWEN_COORD_SCALE) * image_height
        x_max = (bbox_raw[2] / QWEN_COORD_SCALE) * image_width
        y_max = (bbox_raw[3] / QWEN_COORD_SCALE) * image_height

        # Clamp to image bounds
        x_min = max(0.0, min(x_min, image_width))
        y_min = max(0.0, min(y_min, image_height))
        x_max = max(0.0, min(x_max, image_width))
        y_max = max(0.0, min(y_max, image_height))

        # Ensure valid box (min < max)
        if x_min >= x_max or y_min >= y_max:
            logger.warning("Skipping object '%s' with degenerate bbox after conversion", name)
            continue

        objects.append(DetectedObject(
            role=role,
            object_name=name,
            bbox=[x_min, y_min, x_max, y_max],
        ))

    return objects


class QwenGrounder:
    """Wraps Qwen3-VL to detect and localize task-relevant objects.

    Usage:
        grounder = QwenGrounder(model_id="Qwen/Qwen3-VL-8B-Instruct")
        result = grounder.ground(image, "Pick up the soda can")
        for obj in result.objects:
            print(f"{obj.role}: {obj.object_name} at {obj.bbox}")
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
        device: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 1024,
        max_pixels: int = 768 * 768,
        min_pixels: int = 256 * 256,
    ):
        """Initialize the Qwen3-VL grounder.

        Args:
            model_id: HuggingFace model identifier.
            device: Device to load model on. None = auto-detect.
            dtype: Model precision (bfloat16 recommended for RTX 5090).
            max_new_tokens: Maximum tokens to generate.
            max_pixels: Max pixel count for image resizing.
            min_pixels: Min pixel count for image resizing.
        """
        self.device = device or get_device()
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens

        logger.info("Loading Qwen3-VL from %s ...", model_id)

        self.processor = AutoProcessor.from_pretrained(
            model_id,
            mm_processor_kwargs={"max_pixels": max_pixels},
        )
        self.processor.image_processor.max_pixels = max_pixels
        self.processor.image_processor.min_pixels = min_pixels

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=self.dtype,
            device_map=self.device,
        )
        self.model.eval()
        self.model.requires_grad_(False)

        logger.info("Qwen3-VL loaded on %s (%s)", self.device, self.dtype)

    def ground(
        self,
        image: Image.Image,
        task_instruction: str,
        retry_on_failure: bool = True,
    ) -> GroundingResult:
        """Run grounding on a single image.

        Args:
            image: RGB PIL Image.
            task_instruction: Natural language task description.
            retry_on_failure: If True, retry once on JSON parse failure.

        Returns:
            GroundingResult with detected objects and bounding boxes.
        """
        image = image.convert("RGB")
        prompt_text = build_grounding_prompt(task_instruction)
        width, height = image.size

        for attempt in range(2 if retry_on_failure else 1):
            try:
                raw_response = self._generate(image, prompt_text)
                objects = parse_qwen_response(raw_response, width, height)

                if not objects:
                    logger.warning("Qwen returned valid JSON but no objects detected")

                return GroundingResult(
                    objects=objects,
                    raw_response=raw_response,
                    success=True,
                )

            except (json.JSONDecodeError, ValueError, KeyError) as e:
                logger.warning(
                    "Attempt %d: Failed to parse Qwen response: %s",
                    attempt + 1, e,
                )
                if attempt == 0 and retry_on_failure:
                    logger.info("Retrying with explicit JSON instruction...")
                    prompt_text = (
                        prompt_text
                        + "\n\nIMPORTANT: Return ONLY valid JSON. "
                        "No markdown, no explanation, just the JSON array."
                    )
                    continue

                return GroundingResult(
                    objects=[],
                    raw_response=raw_response if "raw_response" in dir() else "",
                    success=False,
                    error_message=str(e),
                )

        # Should not reach here, but just in case
        return GroundingResult(success=False, error_message="Unexpected state")

    def _generate(self, image: Image.Image, prompt_text: str) -> str:
        """Run Qwen3-VL inference on a single image + text prompt.

        Args:
            image: RGB PIL Image.
            prompt_text: The formatted prompt.

        Returns:
            Decoded text output from the model.
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

        text_input = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self.processor(
            images=[image],
            text=[text_input],
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,  # Greedy for deterministic boxes
            )

        # Trim input tokens from output
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return output_text

    def unload(self) -> None:
        """Remove model from GPU memory."""
        del self.model
        del self.processor
        self.model = None
        self.processor = None
        clear_memory(self.device)
        import gc
        gc.collect()
        logger.info("Qwen3-VL unloaded from GPU")
