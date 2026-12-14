"""Multi-positive attack ranking retains collisions and no-attack BCE ownership."""

from __future__ import annotations

import math

import pytest
import torch

from src.training.attack_ranking_loss import attack_frame_ranking_loss


class TestAttackFrameRankingLoss:
    """Check exact normalization, gradient direction and supported boundaries."""

    def test_equal_logits_have_log_two_loss_regardless_of_positive_count(self):
        logits = torch.zeros((1, 2, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 3] = 1
        targets[0, 1, :3, 4] = 1
        loss = attack_frame_ranking_loss(logits, targets)
        assert loss.item() == pytest.approx(math.log(2))
        loss.backward()
        assert torch.all(logits.grad[targets == 1] < 0)
        assert torch.all(logits.grad[targets == 0] > 0)

    def test_all_true_simultaneous_and_colliding_frets_are_positive(self):
        logits = torch.zeros((1, 1, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, [3, 4]] = 1
        targets[0, 0, 1, 7] = 1
        attack_frame_ranking_loss(logits, targets).backward()
        assert torch.all(logits.grad[targets == 1] < 0)
        assert torch.all(logits.grad[targets == 0] > 0)

    def test_incorrect_other_string_logit_increases_loss(self):
        targets = torch.zeros((1, 1, 6, 20))
        targets[0, 0, 0, 3] = 1
        baseline = torch.zeros_like(targets)
        wrong = baseline.clone()
        wrong[0, 0, 5, 12] = 8
        right = baseline.clone()
        right[0, 0, 0, 3] = 8
        assert attack_frame_ranking_loss(wrong, targets) > attack_frame_ranking_loss(
            baseline, targets
        )
        assert attack_frame_ranking_loss(right, targets) < attack_frame_ranking_loss(
            baseline, targets
        )

    @pytest.mark.parametrize("target", [0.0, 1.0])
    def test_no_pairs_return_differentiable_zero(self, target):
        logits = torch.ones((2, 3, 6, 20), requires_grad=True)
        loss = attack_frame_ranking_loss(logits, torch.full_like(logits, target))
        assert loss.item() == 0
        loss.backward()
        assert torch.count_nonzero(logits.grad) == 0

    def test_no_attack_frames_do_not_dilute_ranking_or_receive_gradients(self):
        logits = torch.zeros((1, 4, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 2, 1, 5] = 1
        loss = attack_frame_ranking_loss(logits, targets)
        assert loss.item() == pytest.approx(math.log(2))
        loss.backward()
        assert torch.count_nonzero(logits.grad[:, [0, 1, 3]]) == 0
        assert logits.grad[0, 2, 1, 5] < 0

    def test_equal_frame_weighting_matches_explicit_scalar_formula(self):
        logits = torch.zeros((1, 2, 6, 20), dtype=torch.float64)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 0] = 1
        targets[0, 1, 0, :3] = 1
        logits[0, 0, 0, 0] = 2
        logits[0, 1, 0, :3] = torch.tensor([-1.0, 0.0, 1.0])
        expected = (
            math.log1p(math.exp(-2))
            + sum(math.log1p(math.exp(-x)) for x in (-1, 0, 1)) / 3
        ) / 2
        assert attack_frame_ranking_loss(logits, targets).item() == pytest.approx(
            expected
        )

    def test_gradient_check(self):
        logits = torch.randn((1, 1, 6, 20), dtype=torch.float64, requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, [1, 2]] = 1
        assert torch.autograd.gradcheck(
            lambda x: attack_frame_ranking_loss(x, targets), logits
        )

    def test_large_logits_remain_finite(self):
        logits = torch.full((1, 1, 6, 20), 1000.0, requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 0] = 1
        loss = attack_frame_ranking_loss(logits, targets, margin=1)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()

    @pytest.mark.parametrize("margin", [True, -1, float("nan"), float("inf"), "1"])
    def test_invalid_margin(self, margin):
        values = torch.zeros((1, 1, 6, 20))
        with pytest.raises(ValueError, match="finite aligned"):
            attack_frame_ranking_loss(values, values, margin=margin)

    @pytest.mark.parametrize(
        "change", ["shape", "empty", "nan", "nonbinary", "integer"]
    )
    def test_invalid_inputs(self, change):
        logits = torch.zeros((1, 1, 6, 20))
        targets = logits.clone()
        if change == "shape":
            targets = targets[..., :19]
        elif change == "empty":
            logits, targets = logits[:0], targets[:0]
        elif change == "nan":
            logits[0, 0, 0, 0] = torch.nan
        elif change == "nonbinary":
            targets[0, 0, 0, 0] = 0.5
        else:
            logits = logits.long()
        with pytest.raises(ValueError, match="finite aligned"):
            attack_frame_ranking_loss(logits, targets)
