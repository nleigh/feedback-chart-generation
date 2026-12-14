"""Optional discrimination of simultaneous attacks from same-frame alternatives."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

ATTACK_RANKING_VERSION = "attack-frame-multipositive-logmeanexp-v1"


def validate_attack_ranking_policy(
    weight: float, margin: float, *, attack_enabled: bool
) -> bool:
    """Require explicit finite ranking settings and retain base attack supervision."""
    if (
        not isinstance(attack_enabled, bool)
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or v < 0
            for v in (weight, margin)
        )
        or (weight > 0 and not attack_enabled)
        or (weight == 0 and margin != 0)
    ):
        raise ValueError(
            "Attack ranking requires finite nonnegative settings and an enabled attack head"
        )
    return weight > 0


def attack_frame_ranking_loss(
    logits: torch.Tensor, targets: torch.Tensor, *, margin: float = 0.0
) -> torch.Tensor:
    """Rank each annotated attack above pooled incorrect same-frame coordinates.

    For each frame containing positives and negatives, take log-mean-exp of
    negative logits across all six strings and twenty frets. Average softplus
    of that value minus each positive logit plus margin over positives, then
    average eligible frames equally. Positives never compete with each other.
    Frames without attacks or without negatives receive a differentiable zero;
    this optional term must supplement the existing full-frame BCE objective.
    Computation is linear in the number of cells, without pairwise tensors.
    """
    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(margin)
        or margin < 0
        or logits.ndim != 4
        or logits.shape[-2:] != (6, 20)
        or targets.shape != logits.shape
        or logits.numel() == 0
        or not logits.is_floating_point()
        or logits.device != targets.device
        or not torch.isfinite(logits).all()
        or not torch.all((targets == 0) | (targets == 1))
    ):
        raise ValueError(
            "Attack ranking requires finite aligned binary targets and margin"
        )
    values = logits.reshape(-1, 120)
    if values.dtype in (torch.float16, torch.bfloat16):
        values = values.float()
    positive = targets.reshape(-1, 120).bool()
    counts = positive.sum(dim=-1)
    eligible = (counts > 0) & (counts < 120)
    if not eligible.any():
        return values.reshape(-1)[:0].sum()
    values, positive, counts = values[eligible], positive[eligible], counts[eligible]
    negative_mean = torch.logsumexp(values.masked_fill(positive, -torch.inf), dim=-1)
    negative_mean = negative_mean - (120 - counts).to(values.dtype).log()
    penalties = F.softplus(negative_mean[:, None] - values + margin)
    per_frame = (penalties * positive).sum(dim=-1) / counts
    return per_frame.mean()
