"""Independent token interventions preserve labels and sequence alignment."""

from __future__ import annotations

import pytest
import torch

from src.training.audiofret_context_factorial import factorial_context_inputs


class TestFactorialContext:
    """Check interventions, control sequences and malformed inputs."""

    def test_factorial_changes_only_unknown_history(self) -> None:
        labels = torch.tensor([[5, 6, -100, -100, 7, 8, 1]])
        original = labels.clone()
        result = factorial_context_inputs(
            labels,
            torch.tensor([[90, 91, 12, 13, 92, 93, 1]]),
            torch.tensor([[21, 22, 23]]),
            start_id=2,
            pad_id=0,
        )
        for name, middle in {
            "pad": [0, 0],
            "generated_both": [12, 13],
            "generated_tab": [12, 0],
            "observed_duration": [0, 22],
            "generated_tab_observed_duration": [12, 22],
        }.items():
            assert result[name].tolist() == [[2, 5, 6, *middle, 7, 8]]
        assert torch.equal(labels, original)

    def test_known_control_identical(self) -> None:
        labels = torch.tensor([[5, 6, 7, 8, 1]])
        result = factorial_context_inputs(
            labels,
            torch.full_like(labels, 99),
            torch.tensor([[20, 21]]),
            start_id=2,
            pad_id=0,
        )
        assert all(torch.equal(value, result["pad"]) for value in result.values())

    @pytest.mark.parametrize(
        "labels,durations",
        [
            ([5, -100, 1], [20]),
            ([-100, -100, -100], [20]),
            ([-100, -100, 1], []),
            ([-100, -100, 1], [-1]),
            ([5, 6], [20]),
        ],
    )
    def test_rejects_misalignment(self, labels: list, durations: list) -> None:
        target = torch.tensor([labels])
        with pytest.raises(ValueError):
            factorial_context_inputs(
                target,
                torch.ones_like(target),
                torch.tensor([durations]),
                start_id=2,
                pad_id=0,
            )
