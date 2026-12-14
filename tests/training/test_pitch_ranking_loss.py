"""Equal-pitch ranking preserves true unisons and baseline silence learning."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.training import trainer
from src.training.pitch_ranking_loss import equal_pitch_ranking_loss

TUNING = [40, 45, 50, 55, 59, 64]


class TestEqualPitchRanking:
    """Only unannotated alternative positions receive a negative ranking label."""

    def test_gradient_targets_equal_pitch_other_string_only(self):
        logits = torch.zeros((1, 1, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 5] = 1
        equal_pitch_ranking_loss(logits, targets, open_midi=TUNING).backward()
        assert logits.grad[0, 0, 0, 5] < 0
        assert logits.grad[0, 0, 1, 0] > 0
        assert torch.count_nonzero(logits.grad) == 2

    def test_real_unison_has_no_mutual_penalty(self):
        logits = torch.zeros((1, 1, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 5] = targets[0, 0, 1, 0] = 1
        loss = equal_pitch_ranking_loss(logits, targets, open_midi=TUNING)
        assert loss.item() == 0
        loss.backward()
        assert torch.count_nonzero(logits.grad) == 0

    def test_unison_members_both_beat_unannotated_third_position(self):
        logits = torch.zeros((1, 1, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 10] = targets[0, 0, 1, 5] = 1
        equal_pitch_ranking_loss(logits, targets, open_midi=TUNING).backward()
        assert logits.grad[0, 0, 0, 10] < 0
        assert logits.grad[0, 0, 1, 5] < 0
        assert logits.grad[0, 0, 2, 0] > 0
        assert torch.count_nonzero(logits.grad) == 3

    def test_silent_extreme_half_precision_is_differentiable_zero(self):
        logits = torch.full(
            (1, 1, 6, 20), 60000.0, dtype=torch.float16, requires_grad=True
        )
        loss = equal_pitch_ranking_loss(
            logits, torch.zeros_like(logits), open_midi=TUNING
        )
        assert loss.item() == 0
        loss.backward()
        assert torch.count_nonzero(logits.grad) == 0

    def test_conflicting_strings_are_excluded(self):
        logits = torch.zeros((1, 1, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 4:6] = 1
        assert equal_pitch_ranking_loss(logits, targets, open_midi=TUNING).item() == 0

    def test_tuning_changes_competitor(self):
        logits = torch.zeros((1, 1, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 7] = 1
        equal_pitch_ranking_loss(
            logits, targets, open_midi=[38, 45, 50, 55, 59, 64]
        ).backward()
        assert logits.grad[0, 0, 1, 0] > 0
        assert logits.grad[0, 0, 1, 2] == 0

    def test_correct_order_has_lower_loss(self):
        logits = torch.zeros((1, 1, 6, 20))
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 5] = 1
        before = equal_pitch_ranking_loss(logits, targets, open_midi=TUNING)
        logits[0, 0, 0, 5] = 2
        assert equal_pitch_ranking_loss(logits, targets, open_midi=TUNING) < before

    def test_active_extreme_half_precision_is_finite(self):
        logits = torch.full((1, 1, 6, 20), 60000.0, dtype=torch.float16)
        logits[0, 0, 0, 5] = -60000.0
        logits.requires_grad_()
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 5] = 1
        loss = equal_pitch_ranking_loss(logits, targets, open_midi=TUNING)
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(logits.grad).all()

    def test_nonoverlapping_tuning_has_no_pairs(self):
        logits = torch.zeros((1, 1, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 5] = 1
        loss = equal_pitch_ranking_loss(
            logits, targets, open_midi=[0, 21, 42, 63, 84, 105]
        )
        assert loss.item() == 0
        loss.backward()
        assert torch.count_nonzero(logits.grad) == 0

    @pytest.mark.parametrize("invalid", [float("nan"), 0.5, -1])
    def test_invalid_targets_rejected(self, invalid):
        with pytest.raises(ValueError, match="binary"):
            equal_pitch_ranking_loss(
                torch.zeros((1, 1, 6, 20)),
                torch.full((1, 1, 6, 20), invalid),
                open_midi=TUNING,
            )


class TestPitchRankingIntegration:
    """Opt-in training adds no model state and retains full BCE."""

    @pytest.fixture
    def model(self, monkeypatch):
        monkeypatch.setattr(trainer, "GuitarTabCRNN", lambda **kwargs: nn.Linear(1, 1))
        return trainer.CRNNLightningModule(
            compile_model=False,
            pitch_ranking_weight=0.2,
            pitch_ranking_open_midi=TUNING,
        )

    def test_enabled_silence_remains_bce(self, model):
        logits = torch.zeros((1, 1, 6, 20), requires_grad=True)
        targets = torch.zeros_like(logits)
        assert torch.equal(
            model._fret_objective(logits, targets), model.bce_loss(logits, targets)
        )
        model._fret_objective(logits, targets).backward()
        assert torch.all(logits.grad > 0)

    def test_enabled_active_objective_adds_weighted_ranking(self, model):
        logits = torch.zeros((1, 1, 6, 20))
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 5] = 1
        expected = model.bce_loss(logits, targets) + 0.2 * equal_pitch_ranking_loss(
            logits, targets, open_midi=TUNING
        )
        assert torch.equal(model._fret_objective(logits, targets), expected)

    def test_disabled_is_exact_baseline_and_adds_no_state(self, model):
        baseline = trainer.CRNNLightningModule(compile_model=False)
        assert model.state_dict().keys() == baseline.state_dict().keys()
        logits = torch.randn((1, 1, 6, 20))
        targets = torch.zeros_like(logits)
        assert torch.equal(
            baseline._fret_objective(logits, targets),
            baseline.bce_loss(logits, targets),
        )
        assert model.hparams.pitch_ranking_open_midi == TUNING
        assert model.hparams.pitch_ranking_weight == 0.2

    @pytest.mark.parametrize(
        "weight,tuning",
        [
            (True, TUNING),
            (-1, TUNING),
            (float("nan"), TUNING),
            (0.2, None),
            (0.2, [40] * 5),
            (0.2, [True] * 6),
        ],
    )
    def test_invalid_policy_rejected_before_model_creation(self, weight, tuning):
        with pytest.raises(ValueError):
            trainer.CRNNLightningModule(
                pitch_ranking_weight=weight, pitch_ranking_open_midi=tuning
            )
