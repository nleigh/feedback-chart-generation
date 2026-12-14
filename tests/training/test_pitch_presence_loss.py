"""Pitch union probabilities and optional objective integration."""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.training import trainer
from src.training.pitch_presence_loss import pitch_presence_loss

TUNING = [40, 45, 50, 55, 59, 64]


class TestPitchPresenceLoss:
    """Check exact pooling, silence, unisons and numerical stability."""

    def test_matches_direct_probability_union(self):
        torch.manual_seed(7)
        logits = torch.randn(1, 2, 6, 20)
        targets = torch.zeros_like(logits)
        targets[0, 0, 0, 5] = 1
        predictions, truth = [], []
        for pitch in range(40, 84):
            positions = [
                (s, pitch - b) for s, b in enumerate(TUNING) if 0 <= pitch - b < 20
            ]
            p = torch.stack([logits[..., s, f].sigmoid() for s, f in positions], -1)
            y = torch.stack([targets[..., s, f] for s, f in positions], -1)
            predictions.append(1 - (1 - p).prod(-1))
            truth.append(y.amax(-1))
        expected = F.binary_cross_entropy(
            torch.stack(predictions, -1), torch.stack(truth, -1)
        )
        assert torch.allclose(
            pitch_presence_loss(logits, targets, open_midi=TUNING), expected
        )

    def test_alternative_fingering_and_unison_have_same_pitch_target(self):
        logits = torch.zeros(1, 1, 6, 20)
        a = torch.zeros_like(logits)
        b = torch.zeros_like(logits)
        a[..., 0, 5] = 1
        b[..., 1, 0] = 1
        assert torch.equal(
            pitch_presence_loss(logits, a, open_midi=TUNING),
            pitch_presence_loss(logits, b, open_midi=TUNING),
        )
        assert torch.equal(
            pitch_presence_loss(logits, a, open_midi=TUNING),
            pitch_presence_loss(logits, a + b, open_midi=TUNING),
        )

    @pytest.mark.parametrize("value", [-1000.0, 1000.0])
    def test_extreme_logits_have_finite_loss_and_gradients(self, value):
        logits = torch.full((1, 1, 6, 20), value, requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[..., 0, 5] = 1
        loss = pitch_presence_loss(logits, targets, open_midi=TUNING)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(logits.grad).all()

    def test_silence_pushes_all_positions_down(self):
        logits = torch.zeros(1, 1, 6, 20, requires_grad=True)
        pitch_presence_loss(
            logits, torch.zeros_like(logits), open_midi=TUNING
        ).backward()
        assert (logits.grad > 0).all()

    def test_enabled_and_disabled_objectives(self, monkeypatch):
        monkeypatch.setattr(trainer, "GuitarTabCRNN", lambda **kwargs: nn.Linear(1, 1))
        base = trainer.CRNNLightningModule(compile_model=False)
        enabled = trainer.CRNNLightningModule(
            compile_model=False, pitch_presence_weight=0.2
        )
        logits = torch.zeros(1, 1, 6, 20)
        labels = torch.zeros_like(logits)
        assert torch.equal(
            base._fret_objective(logits, labels), base.bce_loss(logits, labels)
        )
        expected = enabled.bce_loss(logits, labels) + 0.2 * pitch_presence_loss(
            logits, labels, open_midi=TUNING
        )
        assert torch.equal(enabled._fret_objective(logits, labels), expected)
        assert base.state_dict().keys() == enabled.state_dict().keys()
        assert enabled.hparams.pitch_presence_weight == 0.2

    @pytest.mark.parametrize(
        "problem", ["nan", "nonbinary", "shape", "empty", "overflow"]
    )
    def test_invalid_inputs_rejected(self, problem):
        logits = torch.zeros(1, 1, 6, 20)
        labels = torch.zeros_like(logits)
        if problem == "nan":
            logits[0, 0, 0, 0] = float("nan")
        elif problem == "nonbinary":
            labels[0, 0, 0, 0] = 0.5
        elif problem == "shape":
            labels = labels[..., :19]
        elif problem == "empty":
            logits, labels = logits[:0], labels[:0]
        else:
            logits = torch.full_like(logits, 1e38)
        with pytest.raises(ValueError):
            pitch_presence_loss(logits, labels, open_midi=TUNING)

    @pytest.mark.parametrize("weight", [True, -1, float("nan"), float("inf")])
    def test_invalid_weight_rejected(self, weight):
        with pytest.raises(ValueError):
            trainer.CRNNLightningModule(pitch_presence_weight=weight)
