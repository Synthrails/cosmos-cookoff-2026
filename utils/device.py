"""Centralized device selection: cuda > mps > cpu."""

import torch


def get_device() -> str:
    """Return best available device: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_model_dtype(device: str | None = None) -> torch.dtype:
    """Return appropriate model dtype for the given device.

    bfloat16 on CUDA (if supported), float32 otherwise.
    MPS has incomplete bfloat16 support which produces NaNs.
    """
    if device is None:
        device = get_device()
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def clear_memory(device: str) -> None:
    """Free cached memory for the given device."""
    if device and device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()
