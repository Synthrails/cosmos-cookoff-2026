"""
Policy Model with LoRA: Loads a LeRobot policy (Pi-0, Pi-0 Fast, or Pi-0.5),
applies LoRA adapters, and implements flow matching loss for training.

Supported models:
  - pi0:     Pi-0 (~3.3B params, PaliGemma VLM + Gemma action expert)
  - pi0fast: Pi-0 Fast (lighter/faster variant, attention-only LoRA recommended)
  - pi0_5:   Pi-0.5 (latest iteration with architectural improvements)

Flow matching loss (rectified flow):
    t ~ Uniform(0, 1)
    epsilon ~ Normal(0, I)
    x_t = (1 - t) * epsilon + t * target_action
    v_theta = model(x_t, t, observations, instruction)
    loss = MSE(v_theta, target_action - epsilon)
"""

import importlib
import logging
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.device import get_device

logger = logging.getLogger(__name__)

# Registry mapping policy_type -> list of (module_path, class_name) to try.
# Multiple paths are listed for compatibility across LeRobot versions.
POLICY_REGISTRY: dict[str, list[tuple[str, str]]] = {
    "pi0": [
        ("lerobot.common.policies.pi0.modeling_pi0", "PI0Policy"),
        ("lerobot.policies.pi0.modeling_pi0", "PI0Policy"),
    ],
    "pi0fast": [
        ("lerobot.common.policies.pi0fast.modeling_pi0fast", "PI0FastPolicy"),
        ("lerobot.common.policies.pi0_fast.modeling_pi0_fast", "PI0FastPolicy"),
        ("lerobot.policies.pi0_fast.modeling_pi0_fast", "PI0FastPolicy"),
    ],
    "pi0_5": [
        ("lerobot.common.policies.pi05.modeling_pi05", "PI05Policy"),
        ("lerobot.policies.pi05.modeling_pi05", "PI05Policy"),
    ],
}


def _load_policy_class(policy_type: str):
    """Dynamically load a LeRobot policy class by type name.

    Args:
        policy_type: One of "pi0", "pi0fast", "pi0_5".

    Returns:
        The policy class (e.g. PI0Policy).

    Raises:
        ValueError: If policy_type is unknown.
        ImportError: If no import path works.
    """
    candidates = POLICY_REGISTRY.get(policy_type)
    if not candidates:
        raise ValueError(
            f"Unknown policy_type: {policy_type!r}. "
            f"Choose from: {list(POLICY_REGISTRY.keys())}"
        )

    errors = []
    for module_path, class_name in candidates:
        try:
            module = importlib.import_module(module_path)
            return getattr(module, class_name)
        except (ImportError, AttributeError) as e:
            errors.append(f"  {module_path}.{class_name}: {e}")
            continue

    raise ImportError(
        f"Could not import policy class for {policy_type!r}. Tried:\n"
        + "\n".join(errors)
    )


@dataclass
class FlowMatchingConfig:
    """Configuration for flow matching loss."""
    sigma_min: float = 0.001
    action_chunk_size: int = 50
    action_dim: int = 16


class PolicyWithLoRA(nn.Module):
    """LeRobot policy wrapped with LoRA adapters for efficient fine-tuning.

    Supports Pi-0, Pi-0 Fast, and Pi-0.5 via the policy_type parameter.
    Applies LoRA via PEFT and exposes a clean interface for the training loop.
    """

    def __init__(
        self,
        checkpoint: str = "lerobot/pi0_base",
        policy_type: str = "pi0",
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_target_modules: list[str] | None = None,
        lora_dropout: float = 0.0,
        device: str | None = None,
        dtype: str = "bfloat16",
    ):
        """Load a LeRobot policy and apply LoRA adapters.

        Args:
            checkpoint: HuggingFace model ID (e.g. "physical-intelligence/pi0").
            policy_type: Which policy architecture to load.
                One of "pi0", "pi0fast", "pi0_5".
            lora_rank: LoRA rank.
            lora_alpha: LoRA alpha scaling factor.
            lora_target_modules: Which modules to apply LoRA to.
                None = all linear layers.
            lora_dropout: Dropout for LoRA layers.
            device: Device to load on. None = auto-detect.
            dtype: Model precision ("bfloat16" or "float32").
        """
        super().__init__()

        self.device = device or get_device()
        self.dtype_str = dtype
        self.torch_dtype = getattr(torch, dtype)
        self.policy_type = policy_type

        logger.info("Loading %s from %s ...", policy_type, checkpoint)

        PolicyClass = _load_policy_class(policy_type)
        self.policy = PolicyClass.from_pretrained(checkpoint)
        self.policy.to(device=device, dtype=self.torch_dtype)

        # Apply LoRA
        self._apply_lora(
            rank=lora_rank,
            alpha=lora_alpha,
            target_modules=lora_target_modules,
            dropout=lora_dropout,
        )

        # Count parameters
        total, trainable = self._count_params()
        logger.info(
            "%s loaded: %s total params, %s trainable (%.1f%%)",
            policy_type, _format_params(total), _format_params(trainable),
            100.0 * trainable / total,
        )

    def _apply_lora(
        self,
        rank: int,
        alpha: int,
        target_modules: list[str] | None,
        dropout: float,
    ) -> None:
        """Apply LoRA adapters to the model using PEFT."""
        from peft import LoraConfig, get_peft_model

        # Freeze all parameters first
        for param in self.policy.parameters():
            param.requires_grad = False

        # Configure LoRA
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=target_modules,  # None = all linear layers
            lora_dropout=dropout,
            bias="none",
            task_type=None,  # Custom model, not a standard task
        )

        # Apply LoRA to the flow matching model inside the policy
        # The PI0Policy wraps PI0FlowMatching which contains the actual model
        self.policy.model = get_peft_model(self.policy.model, lora_config)

        logger.info(
            "LoRA applied: rank=%d, alpha=%d, target_modules=%s",
            rank, alpha, target_modules or "all_linear",
        )

    def _count_params(self) -> tuple[int, int]:
        """Count total and trainable parameters."""
        total = sum(p.numel() for p in self.policy.parameters())
        trainable = sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
        return total, trainable

    def get_param_counts(self) -> dict[str, int]:
        """Return parameter counts as a dict."""
        total, trainable = self._count_params()
        return {
            "total_params": total,
            "trainable_params": trainable,
            "frozen_params": total - trainable,
        }

    def forward(self, batch: dict) -> dict:
        """Forward pass through the policy for training.

        The LeRobot PI0Policy handles flow matching internally during
        training. We delegate to its forward method.

        Args:
            batch: Dict with keys expected by PI0Policy.

        Returns:
            Dict with "loss" and any other outputs from the policy.
        """
        return self.policy.forward(batch)

    def parameters(self):
        """Return only trainable parameters (LoRA weights)."""
        return (p for p in self.policy.parameters() if p.requires_grad)

    def all_parameters(self):
        """Return all parameters including frozen ones."""
        return self.policy.parameters()

    def train(self, mode: bool = True):
        """Set training mode."""
        self.policy.train(mode)
        return self

    def eval(self):
        """Set evaluation mode."""
        self.policy.eval()
        return self

    def state_dict(self, *args, **kwargs):
        """Return only LoRA state dict for checkpointing."""
        from peft import get_peft_model_state_dict
        return get_peft_model_state_dict(self.policy.model)

    def load_lora_state_dict(self, state_dict: dict) -> None:
        """Load LoRA weights from a state dict."""
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(self.policy.model, state_dict)

    def save_lora(self, path: str) -> None:
        """Save LoRA adapter weights."""
        self.policy.model.save_pretrained(path)
        logger.info("LoRA weights saved to %s", path)

    def load_lora(self, path: str) -> None:
        """Load LoRA adapter weights."""
        from peft import PeftModel
        self.policy.model = PeftModel.from_pretrained(
            self.policy.model.base_model.model, path
        )
        logger.info("LoRA weights loaded from %s", path)


# Backward-compatible alias
Pi0WithLoRA = PolicyWithLoRA


class FlowMatchingLoss(nn.Module):
    """Standalone flow matching loss for custom training loops.

    Use this if you need to compute flow matching loss outside of the
    LeRobot PI0Policy's built-in training logic.

    Flow matching (rectified flow):
        t ~ Uniform(0, 1)
        epsilon ~ Normal(0, I)
        x_t = (1 - t) * epsilon + t * target_action
        velocity_target = target_action - epsilon
        loss = MSE(model_output, velocity_target)
    """

    def __init__(self, sigma_min: float = 0.001):
        """Initialize flow matching loss.

        Args:
            sigma_min: Minimum noise scale to avoid degenerate samples.
        """
        super().__init__()
        self.sigma_min = sigma_min

    def forward(
        self,
        model_fn: callable,
        target_actions: torch.Tensor,
        action_mask: torch.Tensor,
        **model_kwargs,
    ) -> dict[str, torch.Tensor]:
        """Compute flow matching loss.

        Args:
            model_fn: Callable that takes (noisy_actions, timestep, **kwargs)
                and returns predicted velocity.
            target_actions: [B, T, D] target action chunks.
            action_mask: [B, T] boolean mask (True = valid timestep).
            **model_kwargs: Additional inputs passed to model_fn
                (observations, instructions, states, etc.).

        Returns:
            Dict with "loss", "mse_per_sample" keys.
        """
        batch_size = target_actions.shape[0]
        device = target_actions.device
        dtype = target_actions.dtype

        # Sample timesteps: t ~ Uniform(0, 1)
        t = torch.rand(batch_size, 1, 1, device=device, dtype=dtype)

        # Sample noise: epsilon ~ Normal(0, I)
        epsilon = torch.randn_like(target_actions)

        # Interpolate: x_t = (1 - t) * epsilon + t * target_action
        # With sigma_min for numerical stability
        t_clamped = t * (1.0 - self.sigma_min) + self.sigma_min
        x_t = (1.0 - t_clamped) * epsilon + t_clamped * target_actions

        # Target velocity: v* = target_action - epsilon
        velocity_target = target_actions - epsilon

        # Model prediction
        velocity_pred = model_fn(
            noisy_actions=x_t,
            timestep=t.squeeze(-1).squeeze(-1),  # [B]
            **model_kwargs,
        )

        # MSE loss, masked to valid timesteps only
        error = (velocity_pred - velocity_target) ** 2  # [B, T, D]
        error = error.mean(dim=-1)  # [B, T] average over action dim

        # Apply mask
        if action_mask is not None:
            error = error * action_mask.float()
            # Average over valid timesteps per sample
            valid_counts = action_mask.float().sum(dim=-1).clamp(min=1)
            mse_per_sample = error.sum(dim=-1) / valid_counts  # [B]
        else:
            mse_per_sample = error.mean(dim=-1)  # [B]

        loss = mse_per_sample.mean()

        return {
            "loss": loss,
            "mse_per_sample": mse_per_sample.detach(),
        }


def _format_params(n: int) -> str:
    """Format parameter count as human-readable string."""
    if n >= 1e9:
        return f"{n / 1e9:.1f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def estimate_memory_usage(
    total_params: int,
    trainable_params: int,
    batch_size: int,
    dtype: str = "bfloat16",
) -> dict[str, float]:
    """Estimate GPU memory usage in GB.

    Args:
        total_params: Total model parameters.
        trainable_params: Trainable (LoRA) parameters.
        batch_size: Training batch size.
        dtype: Model dtype.

    Returns:
        Dict with estimated memory breakdown in GB.
    """
    bytes_per_param = 2 if dtype == "bfloat16" else 4

    model_mem = total_params * bytes_per_param / 1e9
    # Optimizer states: 2x for Adam (momentum + variance) on trainable params only
    optimizer_mem = trainable_params * 4 * 2 / 1e9  # float32 optimizer states
    # Gradients: trainable params only
    gradient_mem = trainable_params * bytes_per_param / 1e9
    # Rough activation estimate (depends heavily on sequence length)
    activation_mem = batch_size * 0.5  # ~0.5 GB per sample rough estimate

    total = model_mem + optimizer_mem + gradient_mem + activation_mem

    return {
        "model_gb": model_mem,
        "optimizer_gb": optimizer_mem,
        "gradients_gb": gradient_mem,
        "activations_gb": activation_mem,
        "total_estimated_gb": total,
    }
