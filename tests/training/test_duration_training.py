"""Real trainer integration keeps duration weighting out of validation selection."""

from __future__ import annotations

import pytest
import torch

from src.models.checkpoint_state import (
    checkpoint_duration_weights,
    checkpoint_attack_enabled,
)
from src.training.duration_weighting import duration_weighted_bce
from tests.training.test_attack_training import (
    TestAttackTraining as AttackHelpers,
    attack_dataset,
)

__all__ = ["attack_dataset"]


class TestDurationTraining:
    """Exercise actual dataset batches, optional heads and checkpoint policy."""

    @pytest.mark.parametrize("release_enabled", [False, True])
    def test_training_only_weighting_and_unchanged_other_heads(
        self, attack_dataset, monkeypatch, release_enabled
    ):
        helper = AttackHelpers()
        dataset_options = {"include_release_targets": release_enabled}
        module_options = {
            "release_loss_weight": 0.2 if release_enabled else 0,
            "release_positive_weight": 5 if release_enabled else None,
        }
        plain = tuple(
            x.unsqueeze(0) for x in helper.dataset(attack_dataset, **dataset_options)[0]
        )
        weighted = tuple(
            x.unsqueeze(0)
            for x in helper.dataset(
                attack_dataset, duration_weights=[2, 1, 0.5], **dataset_options
            )[0]
        )
        baseline = helper.module(monkeypatch, **module_options)
        candidate = helper.module(
            monkeypatch, duration_weights=[2, 1, 0.5], **module_options
        )
        a = baseline.training_step(plain, 0)
        b = candidate.training_step(weighted, 0)
        logits = candidate.crnn.fret[:, :, :, 1:21]
        expected = duration_weighted_bce(
            logits, weighted[1], weighted[-1], positive_weight=10
        ) - baseline.bce_loss(logits, plain[1])
        torch.testing.assert_close(b - a, expected)
        a.backward()
        b.backward()
        torch.testing.assert_close(
            candidate.crnn.start.grad, baseline.crnn.start.grad, rtol=0, atol=0
        )
        torch.testing.assert_close(
            candidate.crnn.attack.grad, baseline.crnn.attack.grad, rtol=0, atol=0
        )
        if release_enabled:
            torch.testing.assert_close(
                candidate.crnn.release.grad, baseline.crnn.release.grad, rtol=0, atol=0
            )
        torch.testing.assert_close(
            candidate.validation_step(plain, 0),
            baseline.validation_step(plain, 0),
            rtol=0,
            atol=0,
        )
        with pytest.raises(ValueError, match="Batch"):
            candidate.validation_step(weighted, 0)
        with pytest.raises(ValueError, match="Batch"):
            candidate.training_step(plain, 0)

    def test_roundtrip_and_changed_resume(self, monkeypatch):
        helper = AttackHelpers()
        module = helper.module(monkeypatch, duration_weights=[2, 1, 0.5])
        checkpoint = {"hyper_parameters": dict(module.hparams)}
        module.on_save_checkpoint(checkpoint)
        assert checkpoint_duration_weights(checkpoint) == [2, 1, 0.5]
        assert checkpoint_attack_enabled(checkpoint)
        module.on_load_checkpoint(checkpoint)
        with pytest.raises(ValueError, match="duration"):
            helper.module(monkeypatch).on_load_checkpoint(checkpoint)

    @pytest.mark.parametrize(
        "change", ["weights", "contract", "selection", "missing", "boolean"]
    )
    def test_malformed_checkpoint(self, monkeypatch, change):
        module = AttackHelpers().module(monkeypatch, duration_weights=[2, 1, 0.5])
        checkpoint = {"hyper_parameters": dict(module.hparams)}
        module.on_save_checkpoint(checkpoint)
        if change == "weights":
            checkpoint["duration_weights"] = [1, 1, 1]
        elif change == "contract":
            checkpoint["duration_weight_contract"] = "wrong"
        elif change == "selection":
            checkpoint["duration_validation_objective"] = "weighted"
        elif change == "missing":
            del checkpoint["hyper_parameters"]["duration_weights"]
        else:
            checkpoint["hyper_parameters"]["duration_weights"] = [2, True, 0.5]
        with pytest.raises(ValueError, match="[Dd]uration"):
            checkpoint_attack_enabled(checkpoint)

    def test_legacy_without_duration_metadata(self, monkeypatch):
        module = AttackHelpers().module(monkeypatch)
        checkpoint = {"hyper_parameters": dict(module.hparams)}
        module.on_save_checkpoint(checkpoint)
        for values in (checkpoint, checkpoint["hyper_parameters"]):
            for key in list(values):
                if key.startswith("duration_"):
                    del values[key]
        assert checkpoint_duration_weights(checkpoint) is None
        module.on_load_checkpoint(checkpoint)
