"""
Shared grounding prompt: loads the template from config/pipeline.yaml
and formats it with the task instruction at runtime.

Used by the grounder so the prompt can be edited in one place.
"""

import os
import textwrap

import yaml

_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), os.pardir, "config", "pipeline.yaml",
)

# Hardcoded fallback so things work even without the config file
_DEFAULT_PROMPT = textwrap.dedent("""\
Analyze this image for the robotic manipulation task: '{task_instruction}'.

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
```""")


def _load_template() -> str:
    """Load the prompt template from config/pipeline.yaml."""
    try:
        with open(_CONFIG_PATH) as f:
            cfg = yaml.safe_load(f)
        template = cfg.get("grounder", {}).get("prompt")
        if template and "{task_instruction}" in template:
            return template.strip()
    except (FileNotFoundError, yaml.YAMLError):
        pass
    return _DEFAULT_PROMPT


# Cached at import time
_TEMPLATE: str = _load_template()


def build_grounding_prompt(task_instruction: str) -> str:
    """Build the grounding prompt by inserting the task instruction.

    Args:
        task_instruction: Natural language task description,
            e.g. "Pick up soda can and place it in the box"

    Returns:
        Formatted prompt string.
    """
    return _TEMPLATE.format(task_instruction=task_instruction)
