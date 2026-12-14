"""Optional equal-pitch competition across explicitly tuned guitar strings."""

from __future__ import annotations

from functools import lru_cache
import math

import torch
from torch.nn import functional as F


def validate_pitch_ranking_policy(weight: float, open_midi: list[int] | None) -> None:
    """Require a nonnegative weight and explicit supported tuning when enabled."""
    if (
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not math.isfinite(weight)
        or weight < 0
    ):
        raise ValueError("Pitch ranking weight must be finite and nonnegative")
    if open_midi is not None and (
        len(open_midi) != 6
        or any(
            isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 108
            for v in open_midi
        )
    ):
        raise ValueError("Pitch ranking requires six supported open MIDI pitches")
    if weight and open_midi is None:
        raise ValueError("Enabled pitch ranking requires explicit tuning")


@lru_cache(maxsize=32)
def _equal_pitch_pairs(
    tuning: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    positions = [(string, fret) for string in range(6) for fret in range(20)]
    pairs = [
        (i, j)
        for i, (s, f) in enumerate(positions)
        for j, (other_s, other_f) in enumerate(positions)
        if s != other_s and tuning[s] + f == tuning[other_s] + other_f
    ]
    return tuple(i for i, _ in pairs), tuple(j for _, j in pairs)


def equal_pitch_ranking_loss(
    logits: torch.Tensor, targets: torch.Tensor, *, open_midi: list[int]
) -> torch.Tensor:
    """Rank annotated positions above unannotated equal-pitch alternatives.

    Mean softplus(negative_logit - positive_logit) over eligible directed pairs.
    Both strings must have unambiguous binary fret targets. Annotated unison
    members are never negatives. Silent frames contribute no ranking gradient;
    the full BCE objective must remain enabled for silence and all other cells.
    A no-pair batch returns a differentiable zero without adding model state.
    """
    validate_pitch_ranking_policy(1.0, open_midi)
    if (
        logits.shape != targets.shape
        or logits.ndim != 4
        or logits.shape[-2:] != (6, 20)
        or not torch.isfinite(logits).all()
        or not torch.all((targets == 0) | (targets == 1))
    ):
        raise ValueError("Pitch ranking requires finite logits and binary fret targets")
    left, right = _equal_pitch_pairs(tuple(open_midi))
    values = logits.float().flatten(-2)
    if not left:
        return values.reshape(-1)[:0].sum()
    positive = torch.tensor(left, device=logits.device)
    negative = torch.tensor(right, device=logits.device)
    labels = targets.flatten(-2)
    unambiguous = targets.sum(dim=-1) <= 1
    eligible = (
        (labels[..., positive] == 1)
        & (labels[..., negative] == 0)
        & unambiguous[..., positive // 20]
        & unambiguous[..., negative // 20]
    )
    if not eligible.any():
        return values.reshape(-1)[:0].sum()
    differences = values[..., negative] - values[..., positive]
    return F.softplus(differences[eligible]).mean()
