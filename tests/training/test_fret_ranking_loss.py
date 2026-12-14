"""Competitive fret loss preserves BCE silence learning and checkpoint shape."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.training.fret_ranking_loss import active_fret_cross_entropy
from src.training import trainer


class TestActiveFretRanking:
    """Only unambiguous active strings receive the auxiliary gradient."""

    def test_gradient_favors_target_over_wrong_winner(self):
        logits = torch.zeros((1, 1, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits, dtype=torch.bool)
        targets[0, 0, 0, 4] = True
        loss = active_fret_cross_entropy(logits, targets)
        loss.backward()
        assert logits.grad[0, 0, 0, 4] < 0
        assert logits.grad[0, 0, 0, 3] > 0
        assert torch.count_nonzero(logits.grad[0, 0, 1:]) == 0

    def test_silent_and_conflicting_batch_returns_differentiable_zero(self):
        logits = torch.full(
            (1, 1, 6, 20), 60000.0, dtype=torch.float16, requires_grad=True
        )
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, :2] = 1
        loss = active_fret_cross_entropy(logits, targets)
        assert loss.item() == 0
        loss.backward()
        assert torch.count_nonzero(logits.grad) == 0

    def test_raising_correct_logit_reduces_loss(self):
        logits = torch.zeros((1, 1, 6, 20))
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 3] = 1
        before = active_fret_cross_entropy(logits, targets)
        logits[0, 0, 0, 3] = 2
        assert active_fret_cross_entropy(logits, targets) < before

    @pytest.mark.parametrize("invalid", [float("nan"), 0.5, -1])
    def test_invalid_targets_rejected(self, invalid):
        with pytest.raises(ValueError):
            active_fret_cross_entropy(
                torch.zeros((1, 1, 6, 20)), torch.full((1, 1, 6, 20), invalid)
            )


class TestRankingTrainingIntegration:
    """Zero weight preserves the baseline, while BCE still trains silence."""

    @pytest.fixture
    def model(self, monkeypatch):
        monkeypatch.setattr(trainer, "GuitarTabCRNN", lambda **kwargs: nn.Linear(1, 1))
        return trainer.CRNNLightningModule(compile_model=False, fret_ranking_weight=0.2)

    def test_zero_weight_is_exact_bce(self, model):
        logits = torch.randn((1, 2, 6, 20))
        targets = torch.randint(0, 2, logits.shape).float()
        model.fret_ranking_weight = 0
        assert torch.equal(
            model._fret_objective(logits, targets), model.bce_loss(logits, targets)
        )

    def test_silence_still_receives_bce_gradient(self, model):
        logits = torch.zeros((1, 1, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits)
        model._fret_objective(logits, targets).backward()
        assert torch.all(logits.grad > 0)
        assert model.hparams.fret_ranking_weight == 0.2

    def test_ranking_adds_no_state_keys(self, model):
        baseline = trainer.CRNNLightningModule(compile_model=False)
        assert model.state_dict().keys() == baseline.state_dict().keys()

    @pytest.mark.parametrize("weight", [True, -1, float("nan"), float("inf")])
    def test_invalid_weight(self, weight):
        with pytest.raises(ValueError, match="ranking weight"):
            trainer.CRNNLightningModule(fret_ranking_weight=weight)
