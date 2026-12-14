"""State-verified WiSE-FT and exponential-moving-average weight operations."""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping

import torch


def interpolate_wise_ft(
    pretrained_state: Mapping[str, torch.Tensor],
    finetuned_state: Mapping[str, torch.Tensor],
    alpha: float,
    *,
    allow_unblended: bool = False,
    strict: bool = True,
) -> dict[str, torch.Tensor]:
    """Blend compatible floating weights and preserve discrete model buffers."""
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("WiSE-FT alpha must be in [0, 1]")
    if strict and set(pretrained_state) != set(finetuned_state):
        raise ValueError("WiSE-FT state keys differ")
    if alpha == 1 and not allow_unblended:
        warnings.warn(
            "Unblended weights require dense-polyphony validation before promotion",
            stacklevel=2,
        )
    combined = {}
    for key, fine in finetuned_state.items():
        base = pretrained_state.get(key)
        compatible = base is not None and base.shape == fine.shape
        if strict and not compatible:
            raise ValueError(f"WiSE-FT tensor shape differs for {key}")
        if (
            compatible
            and base is not None
            and base.dtype == fine.dtype
            and torch.equal(base, fine)
        ):
            combined[key] = fine.clone()
        elif (
            compatible
            and base is not None
            and torch.is_floating_point(fine)
            and alpha != 1
        ):
            combined[key] = ((1 - alpha) * base.float() + alpha * fine.float()).to(
                dtype=fine.dtype
            )
        else:
            combined[key] = fine.clone()
    return combined


class EMAWeights:
    """Maintain an exponential moving average over one model's parameters."""

    def __init__(self, averaged: torch.nn.Module, decay: float = 0.995) -> None:
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        self.averaged = averaged
        self.decay = decay

    def update(self, current: torch.nn.Module) -> None:
        """Update parameters and copy mutable buffers without tracking gradients."""
        with torch.no_grad():
            for avg, value in zip(
                self.averaged.parameters(), current.parameters(), strict=True
            ):
                avg.mul_(self.decay).add_(value, alpha=1 - self.decay)
            for avg_buffer, value_buffer in zip(
                self.averaged.buffers(), current.buffers(), strict=True
            ):
                avg_buffer.copy_(value_buffer)
