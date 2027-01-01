"""Restricted epoch-boundary random state for PyTorch training."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

TRAINING_RNG_KEYS = frozenset({"python", "numpy", "torch", "cuda", "augmentation"})


def capture_training_rng(augmentation_rng: random.Random) -> dict[str, Any]:
    """Keep the NumPy generator keys as integers for restricted checkpoint loads."""
    state = np.random.get_state(legacy=True)
    if not isinstance(state, tuple):
        raise ValueError("Training resume requires the NumPy MT19937 generator")
    algorithm, keys, position, has_gauss, cached_gaussian = state
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "augmentation": augmentation_rng.getstate(),
    }


def restore_training_rng(
    state: dict[str, Any], augmentation_rng: random.Random
) -> None:
    """Restore saved random states instead of restarting a resumed epoch's stream."""
    if state.keys() != TRAINING_RNG_KEYS:
        raise ValueError("Resume checkpoint lacks complete training RNG state")
    if len(state["cuda"]) != (
        torch.cuda.device_count() if torch.cuda.is_available() else 0
    ):
        raise ValueError("Resume CUDA RNG device count differs from checkpoint")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    augmentation_rng.setstate(state["augmentation"])
