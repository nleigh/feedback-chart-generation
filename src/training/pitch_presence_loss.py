"""Optional sounding-pitch presence supervision from tablature logits."""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import torch
from torch.nn import functional as F

from src.training.pitch_ranking_loss import validate_pitch_ranking_policy

PITCH_PRESENCE_VERSION = "equal-pitch-noisy-or-bce-v1"


@lru_cache(maxsize=32)
def _pitch_groups(tuning: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    groups: dict[int, list[int]] = {}
    for string, base in enumerate(tuning):
        for fret in range(20):
            groups.setdefault(base + fret, []).append(string * 20 + fret)
    return tuple(tuple(groups[pitch]) for pitch in sorted(groups))


def pitch_presence_loss(
    logits: torch.Tensor, targets: torch.Tensor, *, open_midi: list[int]
) -> torch.Tensor:
    """Supervise the probability that any position produces each modeled pitch.

    Noisy-OR is a pooling model, not an independence claim about guitar strings.
    Targets union equivalent positions, including annotated unisons. Full string/
    fret BCE remains required. Silence contributes negative pitch supervision.
    Subset log-sums compute pooled odds without probability subtraction, retaining
    finite losses and gradients for extreme finite logits.
    """
    validate_pitch_ranking_policy(1.0, open_midi)
    if (
        logits.shape != targets.shape
        or logits.ndim != 4
        or logits.shape[-2:] != (6, 20)
        or not logits.numel()
        or not logits.is_floating_point()
        or not torch.isfinite(logits).all()
        or not torch.all((targets == 0) | (targets == 1))
    ):
        raise ValueError("Pitch presence requires finite logits and binary targets")
    values = logits.float().flatten(-2)
    if (
        not torch.isfinite(values).all()
        or (values.abs() > torch.finfo(torch.float32).max / 12).any()
    ):
        raise ValueError("Pitch presence logits exceed supported float32 range")
    labels = targets.flatten(-2)
    pooled, truth = [], []
    for group in _pitch_groups(tuple(open_midi)):
        subset_sums = [
            values[..., list(subset)].sum(dim=-1)
            for size in range(1, len(group) + 1)
            for subset in combinations(group, size)
        ]
        pooled.append(torch.logsumexp(torch.stack(subset_sums, dim=-1), dim=-1))
        truth.append(labels[..., list(group)].amax(dim=-1))
    return F.binary_cross_entropy_with_logits(
        torch.stack(pooled, dim=-1), torch.stack(truth, dim=-1).float()
    )
