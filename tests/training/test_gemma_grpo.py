"""Tests for GRPO playability reward functions, composite rewards, and policy gradient loss."""

from __future__ import annotations

from itertools import permutations

import pytest
import torch

from src.models.chart import CanonicalNote
from src.training.gemma_grpo import (
    GRPO_REWARD_VERSION,
    compute_biomechanical_reward,
    compute_composite_grpo_reward,
    compute_grpo_advantages,
    compute_grpo_loss,
)


class TestGemmaGRPO:
    """Validate playability rewards, composite rewards, and GRPO loss."""

    def test_chord_order_cannot_change_reward(self) -> None:
        notes = [CanonicalNote(t=0, d=0.2, string=s, fret=5 + s) for s in range(3)]
        expected = compute_composite_grpo_reward(notes, notes)
        assert expected.pitch_accuracy_reward == expected.onset_f1_reward == 1
        for prediction in permutations(notes):
            for reference in permutations(notes):
                assert compute_composite_grpo_reward(prediction, reference) == expected

    def test_maximum_matches_win_over_nearest_first_greedy(self) -> None:
        predicted = [CanonicalNote(t=t, d=0, string=0, fret=24) for t in (0.04, 0.09)]
        references = [CanonicalNote(t=t, d=0, string=0, fret=24) for t in (0, 0.05)]
        result = compute_composite_grpo_reward(
            predicted, references, onset_tolerance_sec=0.05
        )
        assert result.pitch_accuracy_reward == result.onset_f1_reward == 1
        assert result.reward_version == GRPO_REWARD_VERSION
        assert result.onset_tolerance_seconds == 0.05

    def test_onset_only_score_does_not_claim_string_fret_accuracy(self) -> None:
        predicted = [CanonicalNote(t=1, d=0, string=0, fret=5)]
        reference = [CanonicalNote(t=1, d=0, string=1, fret=5)]
        result = compute_composite_grpo_reward(predicted, reference)
        assert result.onset_f1_reward == 1
        assert result.pitch_accuracy_reward == 0

    def test_empty_charts_do_not_earn_perfect_accuracy(self) -> None:
        result = compute_composite_grpo_reward([], [])
        assert result.pitch_accuracy_reward == result.onset_f1_reward == 0
        assert result.total_reward == 0
        assert result.schema_reward == 1

    def test_duplicate_predictions_remain_false_additions(self) -> None:
        note = CanonicalNote(t=1, d=0, string=0, fret=24)
        result = compute_composite_grpo_reward([note, note], [note])
        assert result.pitch_accuracy_reward == result.onset_f1_reward == 0.6667

    @pytest.mark.parametrize("tolerance", [True, -0.01, float("nan"), float("inf")])
    @pytest.mark.parametrize("predictions", [None, []])
    def test_invalid_tolerance_fails_even_for_empty_or_malformed_candidates(
        self, tolerance, predictions
    ) -> None:
        with pytest.raises(ValueError, match="tolerance"):
            compute_composite_grpo_reward(
                predictions, [], onset_tolerance_sec=tolerance
            )

    def test_simultaneous_string_collision_receives_chord_penalty(self) -> None:
        collision = [CanonicalNote(t=0, d=1, string=0, fret=f) for f in (5, 7)]
        playable = [CanonicalNote(t=0, d=1, string=s, fret=5) for s in (0, 1)]
        assert compute_biomechanical_reward(collision) < 0.001
        assert compute_biomechanical_reward(playable) == 1

    def test_grouped_biomechanics_is_permutation_invariant(self) -> None:
        notes = [
            CanonicalNote(t=0, d=0.2, string=0, fret=5),
            CanonicalNote(t=0, d=0.2, string=1, fret=7),
            CanonicalNote(t=0.5, d=0.2, string=2, fret=12),
        ]
        expected = compute_biomechanical_reward(notes)
        for ordering in permutations(notes):
            assert compute_biomechanical_reward(ordering) == expected

    def test_smooth_fingering_has_high_biomechanical_reward(self) -> None:
        smooth_notes = [
            CanonicalNote(t=0.0, d=0.5, string=0, fret=5),
            CanonicalNote(t=0.5, d=0.5, string=0, fret=7),
            CanonicalNote(t=1.0, d=0.5, string=1, fret=5),
        ]
        reward = compute_biomechanical_reward(smooth_notes)
        assert reward > 0.7

    def test_erratic_fret_jumping_has_low_biomechanical_reward(self) -> None:
        erratic_notes = [
            CanonicalNote(t=0.0, d=0.5, string=0, fret=1),
            CanonicalNote(t=0.5, d=0.5, string=0, fret=20),
            CanonicalNote(t=1.0, d=0.5, string=5, fret=2),
        ]
        reward = compute_biomechanical_reward(erratic_notes)
        assert reward < 0.4

    def test_composite_grpo_reward_perfect_match(self) -> None:
        notes = [
            CanonicalNote(t=0.0, d=0.5, string=0, fret=5),
            CanonicalNote(t=0.5, d=0.5, string=0, fret=7),
        ]
        breakdown = compute_composite_grpo_reward(notes, notes)
        assert breakdown.pitch_accuracy_reward == 1.0
        assert breakdown.onset_f1_reward == 1.0
        assert breakdown.schema_reward == 1.0
        assert breakdown.malformed_penalty == 0.0
        assert breakdown.total_reward > 4.0

    def test_composite_grpo_reward_malformed_json(self) -> None:
        gt_notes = [CanonicalNote(t=0.0, d=0.5, string=0, fret=5)]
        breakdown = compute_composite_grpo_reward(None, gt_notes, malformed_json=True)
        assert breakdown.schema_reward == 0.0
        assert breakdown.malformed_penalty == -5.0
        assert breakdown.total_reward == -5.0

    def test_compute_grpo_advantages_zero_mean_unit_variance(self) -> None:
        rewards = [0.2, 0.5, 0.8, 0.9]
        advantages = compute_grpo_advantages(rewards)

        assert len(advantages) == 4
        assert pytest.approx(sum(advantages), abs=1e-4) == 0.0
        assert advantages[3] > advantages[0]

    def test_compute_grpo_loss_backward_pass(self) -> None:
        g = 4
        seq_len = 16
        logprobs = torch.randn(g, seq_len, requires_grad=True)
        old_logprobs = torch.randn(g, seq_len)
        ref_logprobs = torch.randn(g, seq_len)
        advantages = torch.tensor([1.2, 0.4, -0.6, -1.0])

        loss = compute_grpo_loss(logprobs, old_logprobs, ref_logprobs, advantages)
        assert loss.ndim == 0
        loss.backward()
        assert logprobs.grad is not None
        assert not torch.isnan(logprobs.grad).any()

    def test_compute_grpo_loss_uses_sampling_policy_for_ratio(self) -> None:
        logprobs = torch.zeros((1, 2), requires_grad=True)
        old_logprobs = torch.zeros((1, 2))
        ref_logprobs = torch.full((1, 2), -10.0)
        advantages = torch.tensor([1.0])

        loss = compute_grpo_loss(
            logprobs,
            old_logprobs,
            ref_logprobs,
            advantages,
            kl_weight=0.0,
        )

        assert loss.item() == pytest.approx(-1.0)
