"""Cross-hardware PyTorch device, low-VRAM tier, and cache-release helpers."""

from __future__ import annotations

import gc
from typing import Any, Literal

VramTier = Literal["high", "medium", "low", "mps", "cpu"]


def resolve_torch_device(preferred: str = "auto") -> str:
    """Select the best available PyTorch compute device across CUDA, MPS, and CPU."""
    pref = str(preferred or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        return "cpu"

    if pref.startswith("cuda"):
        return pref if torch.cuda.is_available() else "cpu"
    if pref == "mps":
        has_mps = bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
        return "mps" if has_mps else "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def available_vram_gb() -> float | None:
    """Return free CUDA VRAM in GiB, or None when CUDA is unavailable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        free_bytes, _total_bytes = torch.cuda.mem_get_info()
        return round(float(free_bytes) / float(1024**3), 2)
    except Exception:
        return None


def select_vram_tier(
    device: str | None = None, *, free_gb: float | None = None
) -> VramTier:
    """Classify the active compute host into a safe inference memory tier."""
    dev = device or resolve_torch_device("auto")
    if dev == "mps":
        return "mps"
    if not dev.startswith("cuda"):
        return "cpu"
    free = available_vram_gb() if free_gb is None else free_gb
    if free is None:
        return "low"
    if free >= 16.0:
        return "high"
    if free >= 7.5:
        return "medium"
    return "low"


def recommended_inference_profile(
    preferred_device: str = "auto", *, free_gb: float | None = None
) -> dict[str, Any]:
    """Return safe batch/chunk and precision settings for consumer GPUs, MPS, or CPU."""
    device = resolve_torch_device(preferred_device)
    tier = select_vram_tier(device, free_gb=free_gb)
    if tier == "high":
        return {
            "device": device,
            "tier": tier,
            "separator_batch_size": 4,
            "stage1_chunk_sec": 10.0,
            "use_fp16": True,
            "aggressive_cache_clear": False,
        }
    if tier == "medium":
        return {
            "device": device,
            "tier": tier,
            "separator_batch_size": 2,
            "stage1_chunk_sec": 10.0,
            "use_fp16": True,
            "aggressive_cache_clear": True,
        }
    if tier in ("low", "mps"):
        return {
            "device": device,
            "tier": tier,
            "separator_batch_size": 1,
            "stage1_chunk_sec": 6.0,
            "use_fp16": tier == "low",
            "aggressive_cache_clear": True,
        }
    return {
        "device": "cpu",
        "tier": "cpu",
        "separator_batch_size": 1,
        "stage1_chunk_sec": 6.0,
        "use_fp16": False,
        "aggressive_cache_clear": False,
    }


def release_accelerator_cache() -> None:
    """Release Python GC objects and any CUDA/MPS allocator cache safely."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif getattr(torch, "mps", None) and hasattr(torch.mps, "empty_cache"):
            if (
                getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available()
            ):
                torch.mps.empty_cache()
    except Exception:
        pass
