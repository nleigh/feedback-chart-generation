"""Verify portable training policies before model allocation."""

from __future__ import annotations

import pytest
import torch

from src.training.runner import TrainingConfig
from src.training.wise_ft import interpolate_wise_ft


def test_kong_precision_and_accumulation() -> None:
    """Keep the verified Kong precision and preserve its effective batch."""
    options = {"target": "stage1", "architecture": "kong_crnn", "batch_size": 4}
    with pytest.raises(ValueError, match="BiGRUs"):
        TrainingConfig.model_validate({**options, "precision": "bf16"})
    config = TrainingConfig.model_validate({**options, "precision": "fp32_tf32"})
    assert config.schedule("8gb") == (1, 4)
    assert config.schedule("16gb") == (2, 2)


def test_wise_ft_state_contract() -> None:
    """Reject mismatched keys and warn before using unblended weights."""
    base = {"weight": torch.tensor([1.0])}
    fine = {"weight": torch.tensor([3.0])}
    assert interpolate_wise_ft(base, fine, 0.7)["weight"].item() == pytest.approx(2.4)
    with pytest.raises(ValueError, match="keys"):
        interpolate_wise_ft(base, {}, 0.7)
    with pytest.warns(UserWarning, match="dense-polyphony"):
        interpolate_wise_ft(base, fine, 1.0)
