from __future__ import annotations

import pytest
import torch

from src.training.calibration import (
    apply_calibrated_predictions,
    calibrate_thresholds,
)


def test_calibrate_thresholds_perfect_match() -> None:
    """Test that optimal threshold correctly identifies exact targets."""
    # Synthetic probabilities where 0.7 separates true from false
    targets = torch.zeros(10, 6, 20)
    targets[2, 0, 5] = 1
    targets[4, 1, 8] = 1

    probs = torch.full_like(targets, 0.05)
    probs[2, 0, 5] = 0.85
    probs[4, 1, 8] = 0.75

    res = calibrate_thresholds(probs, targets, onset_tolerance_frames=1)

    assert res["best_string_fret_f1"] == pytest.approx(1.0)
    assert 0.1 <= res["fret_threshold"] <= 0.75
    assert res["best_onset_f1"] == pytest.approx(1.0)
    assert res["best_playability_violation_rate"] == pytest.approx(0.0)


def test_calibrate_thresholds_batch_dimension() -> None:
    """Test threshold calibration handling 4D (batch, frames, strings, frets) tensors."""
    targets = torch.zeros(2, 5, 6, 20)
    targets[0, 1, 0, 3] = 1
    targets[1, 2, 2, 4] = 1

    probs = torch.full_like(targets, 0.1)
    probs[0, 1, 0, 3] = 0.9
    probs[1, 2, 2, 4] = 0.8

    res = calibrate_thresholds(probs, targets)
    assert res["best_string_fret_f1"] == pytest.approx(1.0)
    assert res["fret_threshold"] > 0.1


def test_apply_calibrated_predictions() -> None:
    """Test binarizing probability tensor with threshold."""
    probs = torch.tensor([0.2, 0.49, 0.5, 0.8])
    binary = apply_calibrated_predictions(probs, fret_threshold=0.5)
    assert torch.equal(binary, torch.tensor([0.0, 0.0, 1.0, 1.0]))
