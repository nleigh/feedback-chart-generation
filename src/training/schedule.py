"""Shared optimizer and precision policy for Stage-1 entry points."""

from __future__ import annotations

import math


def stage1_schedule(
    architecture: str, lr: float | None, bf16: bool | None, *, cuda: bool
) -> tuple[float, bool]:
    """Resolve the rate and autocast policy before constructing the optimizer."""
    hft = architecture == "hft_transformer"
    if not hft and architecture != "kong_crnn":
        raise ValueError("Unknown Stage-1 architecture")
    rate = float(lr) if lr is not None else (2.5e-5 if hft else 3e-5)
    if hft and not 0 < rate <= 2.5e-5:
        raise ValueError("hFT learning rate must be positive and at most 2.5e-5")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid learning rate")
    if not hft and bf16:
        raise ValueError("Kong CRNN BiGRUs require FP32+TF32; bf16 AMP is unsupported.")
    if hft and cuda and bf16 is False:
        raise ValueError("hFT training on CUDA requires BF16")
    return rate, hft and cuda
