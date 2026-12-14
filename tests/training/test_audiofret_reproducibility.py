"""Protect repeatable training state and evaluation reuse against false identity."""

from __future__ import annotations

import random
from unittest.mock import patch

import numpy as np
import pytest
import torch

from scripts.finetune_tart_audiofret import (
    capture_audiofret_rng,
    interpolate_state_dict,
    restore_audiofret_rng,
    seed_audiofret_rng,
    state_dicts_identical,
    validate_audiofret_resume,
)


class TestAudioFretReproducibility:
    """Cache work and checkpoint reloads must not silently change random streams."""

    def test_cache_independent_training_seed(self) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            seed_audiofret_rng(42)
            first = (random.random(), np.random.rand(), torch.rand(5))
            random.random()
            np.random.rand(19)
            torch.rand(100)
            seed_audiofret_rng(42)
            second = (random.random(), np.random.rand(), torch.rand(5))
        assert first[:2] == second[:2]
        assert torch.equal(first[2], second[2])

    def test_saved_state_reproduces_next_dropout_and_augmentation(
        self, tmp_path
    ) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            seed_audiofret_rng(42)
            augmentation = random.Random(19)
            dropout = torch.nn.Dropout(0.5)
            torch.rand(12)
            augmentation.random()
            state = capture_audiofret_rng(augmentation)
            checkpoint = tmp_path / "rng.pt"
            torch.save(state, checkpoint)

            def next_batch() -> tuple:
                return (
                    random.random(),
                    np.random.rand(),
                    augmentation.random(),
                    dropout(torch.ones(32)),
                    torch.randperm(20),
                )

            expected = next_batch()
            next_batch()
            seed_audiofret_rng(99)
            augmentation.seed(2)
            restore_audiofret_rng(
                torch.load(checkpoint, weights_only=False), augmentation
            )
            actual = next_batch()
        assert expected[:3] == actual[:3]
        assert torch.equal(expected[3], actual[3])
        assert torch.equal(expected[4], actual[4])

    @pytest.mark.parametrize("field", ["cache_key", "training_config", "rng_state"])
    def test_incompatible_resume_rejected(self, field: str) -> None:
        with patch("torch.cuda.is_available", return_value=False):
            state = {
                "cache_key": {"input": 1},
                "training_config": {"seed": 42},
                "rng_state": capture_audiofret_rng(random.Random(1)),
            }
        state[field] = {}
        with pytest.raises(ValueError, match="Resume"):
            validate_audiofret_resume(state, {"input": 1}, {"seed": 42})


class TestUnchangedModelEvidence:
    """Only equal complete model states can reuse their baseline measurements."""

    def test_noop_blend_preserves_values_without_aliasing(self) -> None:
        source = {"weight": torch.linspace(-0.97, 1.03, 1001)}
        for alpha in (0.25, 0.5, 0.7):
            result = interpolate_state_dict(source, source, alpha)
            assert torch.equal(result["weight"], source["weight"])
            assert result["weight"].data_ptr() != source["weight"].data_ptr()
        assert state_dicts_identical(source, {k: v.clone() for k, v in source.items()})

    def test_changed_model_cannot_reuse_baseline(self) -> None:
        source = {"weight": torch.tensor([1.0, 2.0])}
        assert not state_dicts_identical(source, {"weight": torch.tensor([1.0, 2.1])})
        assert not state_dicts_identical(source, {"weight": source["weight"].double()})
        assert not state_dicts_identical(source, {})
        blended = interpolate_state_dict(
            source, {"weight": torch.tensor([2.0, 4.0])}, 0.5
        )
        assert torch.equal(blended["weight"], torch.tensor([1.5, 3.0]))
