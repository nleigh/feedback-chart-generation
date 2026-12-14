"""Unknown context interventions must never invent supervised target labels."""

from __future__ import annotations

import pytest
import torch

from src.training.audiofret_decoder_context import decoder_context_inputs


class TestDecoderContext:
    """Check exact shift alignment and known-history negative controls."""

    def test_changes_only_history_after_masked_targets(self) -> None:
        labels = torch.tensor([[5, 6, -100, -100, 7, 8, 1]])
        original = labels.clone()
        padded, filled = decoder_context_inputs(
            labels, torch.tensor([[9, 9, 12, 13, 9, 9, 1]]), start_id=2, pad_id=0
        )
        assert padded.tolist() == [[2, 5, 6, 0, 0, 7, 8]]
        assert filled.tolist() == [[2, 5, 6, 12, 13, 7, 8]]
        assert torch.equal(labels, original)

    def test_known_only_control_identical(self) -> None:
        labels = torch.tensor([[5, 6, 7, 8, 1]])
        padded, filled = decoder_context_inputs(
            labels, torch.full_like(labels, 99), start_id=2, pad_id=0
        )
        assert torch.equal(padded, filled)

    def test_misaligned_or_masked_generations_rejected(self) -> None:
        labels = torch.tensor([[5, -100, 1]])
        for generated in (torch.tensor([[5, 1]]), labels.clone()):
            with pytest.raises(ValueError):
                decoder_context_inputs(labels, generated, start_id=2, pad_id=0)
