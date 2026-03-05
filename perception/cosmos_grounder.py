"""
Cosmos Reason 2 Grounder: Takes an RGB image + task instruction and returns
bounding boxes of task-relevant objects with semantic roles.

Cosmos Reason 2 (nvidia/Cosmos-Reason2-8B) is a Qwen3-VL fine-tune that
uses chain-of-thought reasoning (<think>...</think>) before producing its
answer.  The prompt and output parsing account for this.
"""

import json
import logging
import re
from dataclasses import dataclass, field

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from perception.grounding_prompt import build_grounding_prompt
from utils.device import clear_memory, get_device

logger = logging.getLogger(__name__)


@dataclass
class DetectedObject:
    """A single detected object with its role, name, and bounding box."""
    role: str               # Effector, Target, Receptacle, Obstacle
    object_name: str        # Human-readable name (e.g., "soda can")
    bbox: list[float]       # [x_min, y_min, x_max, y_max] in pixel coords


@dataclass
class GroundingResult:
    """Result from the grounder for a single image."""
    objects: list[DetectedObject] = field(default_factory=list)
    raw_response: str = ""
    success: bool = True
    error_message: str = ""


# Cosmos Reason 2 (like Qwen3-VL) uses a 0-1000 normalized coordinate system
QWEN_COORD_SCALE = 1000


def _strip_think_blocks(text: str) -> str:
    """Remove <think>...</think> chain-of-thought blocks from model output."""
    if "<think>" in text and "</think>" in text:
        return text.split("</think>")[-1].strip()
    return text


def parse_cosmos_response(
    raw_text: str, image_width: int, image_height: int,
) -> list[DetectedObject]:
    """Parse Cosmos Reason 2 response and convert boxes to pixel coordinates.

    Strips chain-of-thought <think> blocks, then extracts the JSON array
    of detected objects (same schema as grounder).

    Args:
        raw_text: Raw text output from Cosmos Reason 2.
        image_width: Width of the input image in pixels.
        image_height: Height of the input image in pixels.

    Returns:
        List of DetectedObject with pixel-coordinate bounding boxes.
    """
    cleaned = _strip_think_blocks(raw_text)

    # Strip markdown code fences if present
    cleaned = re.sub(r"```json\s*", "", cleaned)
    cleaned = re.sub(r"```\s*$", "", cleaned)
    cleaned = cleaned.strip()

    # Try to extract JSON array from the response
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


class CosmosGrounder:
    """Wraps Cosmos Reason 2 (Qwen3-VL fine-tune) to detect and localize
    task-relevant objects.

    Usage:
        grounder = CosmosGrounder(model_id="nvidia/Cosmos-Reason2-8B")
        result = grounder.ground(image, "Pick up the soda can")
        for obj in result.objects:
            print(f"{obj.role}: {obj.object_name} at {obj.bbox}")
    """

    def __init__(
        self,
        model_id: str = "nvidia/Cosmos-Reason2-8B",
        device: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 4096,
    ):
        """Initialize the Cosmos Reason 2 grounder.

        Args:
            model_id: HuggingFace model identifier.
            device: Device to load model on. None = auto-detect.
            dtype: Model precision.
            max_new_tokens: Maximum tokens to generate (4096 recommended
                for chain-of-thought reasoning).
        """
        self.device = device or get_device()
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens

        logger.info("Loading Cosmos Reason 2 from %s ...", model_id)

        attn_impl = (
            "flash_attention_2" if self.device == "cuda" else "sdpa"
        )

        self.processor = AutoProcessor.from_pretrained(model_id)

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=self.dtype,
            attn_implementation=attn_impl,
            device_map=self.device,
        )
        self.model.eval()
        self.model.requires_grad_(False)

        logger.info(
            "Cosmos Reason 2 loaded on %s (%s, attn=%s)",
            self.device, self.dtype, attn_impl,
        )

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
        base_prompt = build_grounding_prompt(task_instruction)
        # Append chain-of-thought instruction for Cosmos Reason 2
        prompt_text = (
            base_prompt
            + "\n\nAnswer in <think>...</think> then provide ONLY the JSON list."
        )
        width, height = image.size

        for attempt in range(2 if retry_on_failure else 1):
            try:
                raw_response = self._generate(image, prompt_text)
                objects = parse_cosmos_response(raw_response, width, height)

                if not objects:
                    logger.warning("Cosmos returned valid JSON but no objects detected")

                return GroundingResult(
                    objects=objects,
                    raw_response=raw_response,
                    success=True,
                )

            except (json.JSONDecodeError, ValueError, KeyError) as e:
                logger.warning(
                    "Attempt %d: Failed to parse Cosmos response: %s",
                    attempt + 1, e,
                )
                if attempt == 0 and retry_on_failure:
                    logger.info("Retrying with explicit JSON instruction...")
                    prompt_text = (
                        base_prompt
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
        """Run Cosmos Reason 2 inference on a single image + text prompt.

        Uses a system message and ``apply_chat_template(tokenize=True,
        return_dict=True)`` as expected by the Cosmos checkpoint.

        Args:
            image: RGB PIL Image.
            prompt_text: The formatted prompt.

        Returns:
            Decoded text output from the model.
        """
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": "You are a helpful assistant."}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            },
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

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
        logger.info("Cosmos Reason 2 unloaded from GPU")
