"""Optional competition between fret logits at unambiguous active targets."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def active_fret_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    """Rank the single annotated fret above alternatives on active strings.

    Silent and conflicting multi-fret targets receive no ranking gradient; the
    existing BCE objective remains responsible for them. No-active batches return
    a differentiable zero. This term adds no model parameters or output classes.
    """
    if (
        logits.shape != targets.shape
        or logits.ndim != 4
        or logits.shape[-2:] != (6, 20)
        or not torch.isfinite(logits).all()
        or not torch.all((targets == 0) | (targets == 1))
    ):
        raise ValueError("Ranking loss requires finite logits and binary fret targets")
    active = targets.sum(dim=-1) == 1
    if not active.any():
        return logits.float().reshape(-1)[:0].sum()
    return F.cross_entropy(
        logits[active].float(), targets[active].float().argmax(dim=-1)
    )
