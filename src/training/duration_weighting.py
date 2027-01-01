"""Bounded duration-aware positive occupancy supervision."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from src.models.chart import CanonicalNote
from src.training.label_generator import create_binary_targets

DURATION_WEIGHT_VERSION = "duration-bucket-positive-bce-v1"
DURATION_BUCKETS = ("under_250ms", "250ms_to_1s", "at_least_1s")


def validate_duration_weights(weights: Sequence[float]) -> tuple[float, ...]:
    """Require three explicit bounded finite positive multipliers."""
    if not isinstance(weights, (list, tuple)) or len(weights) != 3:
        raise ValueError("Require three duration weights")
    if any(
        isinstance(x, bool)
        or not isinstance(x, (int, float))
        or not math.isfinite(x)
        or not 0.25 <= x <= 4.0
        for x in weights
    ):
        raise ValueError("Duration weights must be finite numbers in [0.25, 4]")
    return tuple(float(x) for x in weights)


def derive_duration_weights(
    event_counts: Sequence[int], positive_exposures: Sequence[float]
) -> tuple[float, ...]:
    """Temper event/exposure ratios and preserve total positive exposure mass.

    Square-root ratios soften event balancing. A common scale followed by
    clipping to [0.25, 4] preserves the exposure-weighted mean of one. Inputs
    must come from training-only, preaugmentation complete-window accounting.
    """
    if len(event_counts) != 3 or len(positive_exposures) != 3:
        raise ValueError("Require three duration buckets")
    if any(
        isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in event_counts
    ):
        raise ValueError("Event counts must be nonnegative integers")
    if any(
        isinstance(x, bool)
        or not isinstance(x, (int, float))
        or not math.isfinite(x)
        or x < 0
        for x in positive_exposures
    ):
        raise ValueError("Positive exposures must be finite and nonnegative")
    events, exposure = sum(event_counts), sum(positive_exposures)
    if not events or not math.isfinite(exposure) or exposure <= 0:
        raise ValueError("Require positive finite training exposure")
    if any((a == 0) != (b == 0) for a, b in zip(event_counts, positive_exposures)):
        raise ValueError("Event and exposure support must agree")
    shares = [x / exposure for x in positive_exposures]
    raw = [
        math.sqrt((n / events) / share) if share else 1.0
        for n, share in zip(event_counts, shares)
    ]
    if not all(math.isfinite(x) and x > 0 for x in raw):
        raise ValueError("Duration ratios exceed supported numeric range")
    low, high = 0.0, 4.0 / min(raw)
    for _ in range(100):
        scale = (low + high) / 2
        mass = sum(
            share * min(4.0, max(0.25, scale * value))
            for share, value in zip(shares, raw)
        )
        if mass < 1.0:
            low = scale
        else:
            high = scale
    result = tuple(min(4.0, max(0.25, (low + high) / 2 * value)) for value in raw)
    if not math.isclose(sum(a * b for a, b in zip(shares, result)), 1.0, abs_tol=1e-10):
        raise ValueError("Duration weights failed mass normalization")
    return validate_duration_weights(result)


def create_duration_weight_targets(
    notes: list[dict[str, Any] | CanonicalNote],
    num_frames: int,
    hop_length_seconds: float,
    weights: Sequence[float],
) -> np.ndarray:
    """Rasterize full-recording positive weights before slicing training windows.

    Bucket identity uses the original reference duration, including zero-length
    rearticulations. Distinct overlapping buckets at the same coordinate share
    the cell equally; duplicate references within one bucket do not multiply
    its contribution. Negative cells are zero. Unsupported coordinates fail.
    """
    values = validate_duration_weights(weights)
    groups: list[list[CanonicalNote]] = [[], [], []]
    for raw in notes:
        note = (
            raw if isinstance(raw, CanonicalNote) else CanonicalNote.model_validate(raw)
        )
        if note.fret >= 20:
            raise ValueError("Duration weighting requires supported frets")
        groups[0 if note.d < 0.25 else 1 if note.d < 1 else 2].append(note)
    masks = np.stack(
        [
            create_binary_targets(group, num_frames, hop_length_seconds)
            for group in groups
        ]
    )
    count = masks.sum(axis=0)
    weighted = (masks * np.asarray(values)[:, None, None, None]).sum(axis=0)
    return (weighted / np.maximum(count, 1)).astype(np.float32)


def weighted_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    positive_weight: torch.Tensor,
    *,
    focal_gamma: float,
) -> torch.Tensor:
    """Apply optional focal modulation while preserving the positive class weights."""
    losses = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=positive_weight,
        reduction="none" if focal_gamma else "mean",
    )
    if not focal_gamma:
        return losses
    error_probability = torch.sigmoid(torch.where(targets.bool(), -logits, logits))
    return (error_probability.pow(focal_gamma) * losses).mean()


def duration_weighted_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    *,
    positive_weight: float,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    """Reweight only positive BCE terms, retaining every negative gradient."""
    if (
        logits.shape != targets.shape
        or logits.shape != weights.shape
        or logits.ndim != 4
        or logits.shape[-2:] != (6, 20)
        or not logits.numel()
        or logits.device != targets.device
        or logits.device != weights.device
        or not logits.is_floating_point()
        or not weights.is_floating_point()
        or not torch.isfinite(logits).all()
        or not torch.isfinite(weights).all()
        or not torch.all((targets == 0) | (targets == 1))
        or not torch.all(weights[targets == 0] == 0)
        or not torch.all((weights[targets == 1] >= 0.25) & (weights[targets == 1] <= 4))
    ):
        raise ValueError(
            "Duration BCE requires aligned finite logits, binary targets and bounded positive weights"
        )
    if (
        isinstance(positive_weight, bool)
        or not isinstance(positive_weight, (int, float))
        or not math.isfinite(positive_weight)
        or positive_weight <= 0
    ):
        raise ValueError("Positive class weight must be finite and positive")
    values = (
        logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    )
    return weighted_bce(
        values,
        targets.to(values.dtype),
        weights.to(values.dtype) * positive_weight,
        focal_gamma=focal_gamma,
    )
