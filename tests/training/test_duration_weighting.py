"""Duration weighting preserves target geometry and negative supervision."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from src.training.duration_weighting import (
    create_duration_weight_targets,
    derive_duration_weights,
    duration_weighted_bce,
    validate_duration_weights,
)
from src.training.label_generator import create_binary_targets


class TestDurationWeighting:
    """Exercise exposure conservation, temporal boundaries and real gradients."""

    def test_training_exposure_mass_and_order(self):
        exposure = [92358, 179175, 42542]
        weights = derive_duration_weights([6865, 5001, 336], exposure)
        assert weights[0] > 1 > weights[1] > weights[2]
        assert sum(a * b for a, b in zip(weights, exposure)) == pytest.approx(
            sum(exposure)
        )
        assert all(0.25 <= x <= 4 for x in weights)

    def test_clipping_preserves_mass(self):
        weights = derive_duration_weights([999999, 1, 1], [1, 999999, 1])
        assert weights[0] == 4
        assert sum(a * b for a, b in zip(weights, [1, 999999, 1])) == pytest.approx(
            1000001
        )

    def test_empty_bucket_and_equal_exposure(self):
        assert derive_duration_weights([0, 2, 3], [0, 20, 30]) == pytest.approx(
            [1, 1, 1]
        )

    @pytest.mark.parametrize(
        "events,exposure",
        [
            ([0, 0, 0], [0, 0, 0]),
            ([1, 2, 3], [0, 2, 3]),
            ([True, 2, 3], [1, 2, 3]),
            ([1, 2, 3], [1, float("nan"), 3]),
            ([1, 2], [1, 2]),
        ],
    )
    def test_invalid_exposure(self, events, exposure):
        with pytest.raises(ValueError):
            derive_duration_weights(events, exposure)

    def test_original_duration_survives_clipping_and_overlap(self):
        notes = [
            {"t": 0, "d": 1.2, "string": 0, "fret": 3},
            {"t": 0.1, "d": 0.1, "string": 0, "fret": 3},
            {"t": 0.25, "d": 0.25, "string": 1, "fret": 4},
            {"t": 0.95, "d": 0, "string": 2, "fret": 0},
        ]
        weights = create_duration_weight_targets(notes, 10, 0.1, [2, 1, 0.5])
        targets = create_binary_targets(notes, 10, 0.1)
        assert np.array_equal(weights > 0, targets > 0)
        assert weights[0, 0, 3] == 0.5
        assert weights[1, 0, 3] == 1.25
        assert weights[-1, 0, 3] == 0.5
        assert weights[-1, 2, 0] == 2
        assert weights[3, 1, 4] == 1

    def test_duplicates_do_not_multiply_and_unisons_remain(self):
        note = {"t": 0, "d": 0.1, "string": 0, "fret": 5}
        other = {**note, "string": 1, "fret": 0}
        a = create_duration_weight_targets([note, other], 5, 0.1, [2, 1, 0.5])
        b = create_duration_weight_targets([note, note, other], 5, 0.1, [2, 1, 0.5])
        assert np.array_equal(a, b)
        assert a[0, 0, 5] == a[0, 1, 0] == 2

    def test_unsupported_fret_fails(self):
        with pytest.raises(ValueError, match="supported"):
            create_duration_weight_targets(
                [{"t": 0, "d": 1, "string": 0, "fret": 20}], 5, 0.1, [1, 1, 1]
            )

    @pytest.mark.parametrize(
        "weights", [[0, 1, 1], [1, 5, 1], [True, 1, 1], [1, math.inf, 1], [1, 1]]
    )
    def test_invalid_weights(self, weights):
        with pytest.raises(ValueError):
            validate_duration_weights(weights)

    def test_negative_gradients_unchanged_and_positive_gradients_scaled(self):
        logits = (
            torch.linspace(-2, 2, 240, dtype=torch.float64)
            .reshape(1, 2, 6, 20)
            .requires_grad_()
        )
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 3] = 1
        targets[0, 1, 2, 4] = 1
        weights = targets.clone()
        weights[0, 0, 0, 3] = 2
        weights[0, 1, 2, 4] = 0.5
        baseline = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=logits.new_tensor(10)
        )
        weighted = duration_weighted_bce(logits, targets, weights, positive_weight=10)
        g0 = torch.autograd.grad(baseline, logits, retain_graph=True)[0]
        g1 = torch.autograd.grad(weighted, logits)[0]
        assert torch.equal(g0[targets == 0], g1[targets == 0])
        torch.testing.assert_close(
            g1[targets == 1], g0[targets == 1] * weights[targets == 1]
        )

    def test_unit_weights_equal_full_bce_and_all_negative_is_not_zero(self):
        logits = torch.zeros(1, 2, 6, 20, requires_grad=True)
        targets = torch.zeros_like(logits)
        loss = duration_weighted_bce(logits, targets, targets, positive_weight=10)
        assert loss.item() == pytest.approx(math.log(2))
        loss.backward()
        assert torch.all(logits.grad > 0)
        targets[0, 0, 0, 0] = 1
        torch.testing.assert_close(
            duration_weighted_bce(logits, targets, targets, positive_weight=10),
            F.binary_cross_entropy_with_logits(
                logits, targets, pos_weight=torch.tensor(10.0)
            ),
        )

    def test_bce_rejects_nonzero_negative_weight(self):
        logits = torch.zeros(1, 2, 6, 20)
        with pytest.raises(ValueError, match="aligned"):
            duration_weighted_bce(
                logits, logits, torch.ones_like(logits), positive_weight=10
            )
