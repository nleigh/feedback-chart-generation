"""Optional ranking integration preserves base BCE and checkpoint semantics."""

from __future__ import annotations

from copy import deepcopy
import sys

import pytest
import torch

from scripts import train_crnn
from src.models.checkpoint_state import checkpoint_attack_enabled
from src.training.attack_ranking_loss import (
    ATTACK_RANKING_VERSION,
    attack_frame_ranking_loss,
    validate_attack_ranking_policy,
)
from tests.training.test_attack_training import (
    TestAttackTraining as AttackHelpers,
    attack_dataset,
)

__all__ = ["attack_dataset"]


class TestAttackRankingTraining:
    """Exercise the actual trainer with controlled independent head parameters."""

    def test_additive_train_and_validation_loss_and_unchanged_sustain_gradient(
        self, attack_dataset, monkeypatch
    ):
        helper = AttackHelpers()
        batch = tuple(t.unsqueeze(0) for t in helper.dataset(attack_dataset)[0])
        baseline = helper.module(monkeypatch, onset_loss_weight=0, fret_loss_weight=0)
        ranked = helper.module(
            monkeypatch,
            onset_loss_weight=0,
            fret_loss_weight=0,
            attack_ranking_weight=0.2,
        )
        base_loss = baseline.training_step(batch, 0)
        ranked_loss = ranked.training_step(batch, 0)
        expected = attack_frame_ranking_loss(ranked.crnn.attack, batch[-1])
        torch.testing.assert_close(ranked_loss, base_loss + 0.2 * expected)
        base_loss.backward()
        ranked_loss.backward()
        inactive = ~batch[-1].any(dim=-1).any(dim=-1)
        torch.testing.assert_close(
            ranked.crnn.attack.grad[inactive],
            baseline.crnn.attack.grad[inactive],
            rtol=0,
            atol=0,
        )
        assert torch.all(
            ranked.crnn.attack.grad[batch[-1].bool()]
            < baseline.crnn.attack.grad[batch[-1].bool()]
        )
        val_base = baseline.validation_step(batch, 0)
        val_ranked = ranked.validation_step(batch, 0)
        torch.testing.assert_close(val_ranked, val_base + 0.2 * expected)

    def test_checkpoint_roundtrip_and_resume_mismatch(self, monkeypatch):
        helper = AttackHelpers()
        ranked = helper.module(
            monkeypatch, attack_ranking_weight=0.2, attack_ranking_margin=0.5
        )
        checkpoint = {"hyper_parameters": dict(ranked.hparams)}
        ranked.on_save_checkpoint(checkpoint)
        assert checkpoint["attack_ranking_contract"] == ATTACK_RANKING_VERSION
        assert checkpoint_attack_enabled(checkpoint)
        ranked.on_load_checkpoint(checkpoint)
        with pytest.raises(ValueError, match="ranking"):
            helper.module(monkeypatch).on_load_checkpoint(checkpoint)

    @pytest.mark.parametrize(
        "change", ["weight", "margin", "contract", "missing", "hyperparameter"]
    )
    def test_checkpoint_rejects_inconsistent_ranking(self, monkeypatch, change):
        module = AttackHelpers().module(monkeypatch, attack_ranking_weight=0.2)
        checkpoint = {"hyper_parameters": dict(module.hparams)}
        module.on_save_checkpoint(checkpoint)
        checkpoint = deepcopy(checkpoint)
        if change == "weight":
            checkpoint["attack_ranking_weight"] = 0.3
        elif change == "margin":
            checkpoint["attack_ranking_margin"] = True
        elif change == "contract":
            checkpoint["attack_ranking_contract"] = "unknown"
        elif change == "missing":
            del checkpoint["attack_ranking_margin"]
        else:
            del checkpoint["hyper_parameters"]["attack_ranking_weight"]
        with pytest.raises(ValueError, match="ranking"):
            checkpoint_attack_enabled(checkpoint)

    def test_legacy_checkpoint_without_ranking_keys_remains_valid(self, monkeypatch):
        module = AttackHelpers().module(monkeypatch)
        checkpoint = {"hyper_parameters": dict(module.hparams)}
        module.on_save_checkpoint(checkpoint)
        for values in (checkpoint, checkpoint["hyper_parameters"]):
            for key in list(values):
                if key.startswith("attack_ranking_"):
                    del values[key]
        assert checkpoint_attack_enabled(checkpoint)
        module.on_load_checkpoint(checkpoint)

    @pytest.mark.parametrize(
        "weight,margin,enabled",
        [
            (True, 0, True),
            (-1, 0, True),
            (0.1, 0, False),
            (0, 1, True),
            (0.1, float("nan"), True),
            (float("inf"), 0, True),
        ],
    )
    def test_invalid_policy(self, weight, margin, enabled):
        with pytest.raises(ValueError, match="Attack ranking"):
            validate_attack_ranking_policy(weight, margin, attack_enabled=enabled)

    def test_yaml_forwards_ranking_settings(self, tmp_path, monkeypatch):
        config = tmp_path / "ranking.yaml"
        config.write_text(
            "training:\n  attack_ranking_weight: 0.2\n  attack_ranking_margin: 0.5\n"
        )
        calls = []
        monkeypatch.setattr(sys, "argv", ["train", "--config", str(config)])
        monkeypatch.setattr(
            train_crnn, "run_training", lambda **kwargs: calls.append(kwargs)
        )
        train_crnn.main()
        assert calls[0]["attack_ranking_weight"] == 0.2
        assert calls[0]["attack_ranking_margin"] == 0.5
