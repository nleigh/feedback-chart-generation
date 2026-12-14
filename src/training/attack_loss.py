"""Independent binary supervision for annotated string/fret starts."""

from __future__ import annotations

import math

import torch

ATTACK_LOSS_VERSION = "string-fret-start-weighted-bce-v1"


def validate_attack_policy(weight: float, positive_weight: float | None) -> bool:
    """Validate the optional loss and require an explicit positive weight."""
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or weight < 0
    ):
        raise ValueError("Attack loss weight must be finite and nonnegative")
    if weight > 0:
        if (
            isinstance(positive_weight, bool)
            or not isinstance(positive_weight, (int, float))
            or not math.isfinite(positive_weight)
            or positive_weight <= 0
        ):
            raise ValueError("Attack training requires a finite positive weight")
    elif positive_weight is not None:
        raise ValueError("Disabled attack training cannot specify positive weight")
    return weight > 0


def note_attack_loss(
    logits: torch.Tensor, targets: torch.Tensor, *, positive_weight: float
) -> torch.Tensor:
    """Score every unpadded start cell, retaining multi-hot collision targets."""
    validate_attack_policy(1.0, positive_weight)
    if (
        logits.ndim != 4
        or logits.shape[-2:] != (6, 20)
        or targets.shape != logits.shape
        or logits.numel() == 0
        or not torch.isfinite(logits).all()
        or not torch.all((targets == 0) | (targets == 1))
    ):
        raise ValueError(
            "Attack logits/targets must be finite aligned binary coordinates"
        )
    return torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets.float(), pos_weight=logits.new_tensor(positive_weight)
    )
