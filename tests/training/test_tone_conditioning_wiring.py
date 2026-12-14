"""Tests for T-R26-7 wiring: synthetic-augmentation guard, config fields, and presets."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.training.runner import TrainingConfig
from src.training.synthetic_augmentation_guard import (
    RARE_ARTICULATION_TECHNIQUES,
    RARE_EXAMPLE_THRESHOLD,
    SYNTHETIC_AUGMENTATION_KEY,
    guard_synthetic_split_isolation,
    is_synthetic_augmentation,
    needs_synthetic_augmentation,
    tag_synthetic_augmentation,
)
from src.training.training_cli import load_config


class TestSyntheticAugmentationGuard:
    def test_rare_articulation_contract_constants(self) -> None:
        assert RARE_ARTICULATION_TECHNIQUES == (
            "pinch_harmonic",
            "pre_bend_release",
            "tap",
        )
        assert RARE_EXAMPLE_THRESHOLD == 200

    def test_needs_synthetic_augmentation_threshold(self) -> None:
        assert needs_synthetic_augmentation(199) is True
        assert needs_synthetic_augmentation(200) is False
        assert needs_synthetic_augmentation(5000) is False
        assert needs_synthetic_augmentation(10, threshold=25) is True

    def test_tag_and_detect(self) -> None:
        row = {"song_id": "s1", "technique": "tap"}
        tagged = tag_synthetic_augmentation(row)
        assert tagged[SYNTHETIC_AUGMENTATION_KEY] is True
        assert tagged["source"] == "tab_to_audio_flow_matching"
        assert SYNTHETIC_AUGMENTATION_KEY not in row
        assert is_synthetic_augmentation(tagged) is True
        assert is_synthetic_augmentation(row) is False

    def test_isolation_guard_allows_train_and_blocks_eval_splits(self) -> None:
        synth = tag_synthetic_augmentation({"song_id": "synth_1"})
        real = {"song_id": "real_1"}
        counts = guard_synthetic_split_isolation(
            {"train": [real, synth], "augment": [synth]}
        )
        assert counts == {"train": 1, "augment": 1}
        with pytest.raises(ValueError, match="holdout=2"):
            guard_synthetic_split_isolation(
                {"train": [real], "holdout": [synth, synth]}
            )
        with pytest.raises(ValueError, match="validation"):
            guard_synthetic_split_isolation({"train": [real], "validation": [synth]})

    def test_isolation_guard_counts_without_offenders(self) -> None:
        real = {"song_id": "real_1"}
        counts = guard_synthetic_split_isolation({"train": [real, real], "val": [real]})
        assert counts == {"train": 0, "val": 0}


class TestTrainingConfigToneFields:
    def _hft_base(self) -> dict:
        return {
            "target": "stage1",
            "architecture": "hft_transformer",
            "precision": "bf16",
            "gradient_checkpointing": True,
            "chunk_microbatch": 4,
            "lr": 2e-5,
        }

    def test_defaults_keep_conditioning_off(self) -> None:
        config = TrainingConfig.model_validate(self._hft_base())
        assert config.tone_conditioning is False
        assert config.tone_dim == 128

    def test_tone_fields_validate(self) -> None:
        config = TrainingConfig.model_validate(
            {**self._hft_base(), "tone_conditioning": True, "tone_dim": 256}
        )
        assert config.tone_conditioning is True
        assert config.tone_dim == 256
        with pytest.raises(ValidationError):
            TrainingConfig.model_validate({**self._hft_base(), "tone_dim": 8})

    def test_hft_guardrails_still_enforced_with_tone(self) -> None:
        with pytest.raises(ValueError, match="hFT requires"):
            TrainingConfig.model_validate(
                {**self._hft_base(), "lr": 1e-3, "tone_conditioning": True}
            )


class TestStage1HFTTonePreset:
    def test_tone_preset_loads_with_conditioning_enabled(self) -> None:
        config = load_config("stage1", "stage1_hft_tone")
        assert config.architecture == "hft_transformer"
        assert config.tone_conditioning is True
        assert config.tone_dim == 128
        assert config.precision == "bf16"
        assert config.gradient_checkpointing is True
        assert config.chunk_microbatch == 4
        assert config.lr <= 2.5e-5

    def test_base_presets_unchanged(self) -> None:
        base = load_config("stage1", "stage1_hft")
        assert base.tone_conditioning is False
        kong = load_config("stage1", None)
        assert kong.architecture == "kong_crnn"
        assert kong.tone_conditioning is False
