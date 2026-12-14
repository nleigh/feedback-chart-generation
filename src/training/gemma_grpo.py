"""Group Relative Policy Optimization (GRPO) playability reward modeling and policy gradient loss."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import Sequence

import numpy as np
import torch

from src.ml.biomechanical_decoder import (
    FingeringPosition,
    compute_chord_span_cost,
    compute_hand_span_cost,
)
from src.models.chart import CanonicalNote
from src.training.event_metrics import EVENT_METRIC_VERSION, score_note_event_onsets

GRPO_REWARD_VERSION = "canonical-events-onset-groups-v2"


@dataclass
class GRPORewardBreakdown:
    """Detailed breakdown of reward components for a sampled candidate chart."""

    pitch_accuracy_reward: float  # 0.0 to 1.0
    onset_f1_reward: float  # 0.0 to 1.0
    biomechanical_reward: float  # 0.0 to 1.0
    schema_reward: float  # 0.0 or 1.0 (1.0 for valid json)
    malformed_penalty: float  # -5.0 if malformed else 0.0
    total_reward: float
    reward_version: str = GRPO_REWARD_VERSION
    event_metric_version: str = EVENT_METRIC_VERSION
    onset_tolerance_seconds: float = 0.02


def compute_biomechanical_reward(notes: Sequence[CanonicalNote]) -> float:
    """Score an order-invariant onset-group ergonomic proxy.

    Average chord span cost and average worst-pair transition cost contribute
    equally before exponential scaling. Sustained occupancy is not modeled.
    """
    ordered = sorted(
        (CanonicalNote.model_validate(n.model_dump()) for n in notes),
        key=lambda n: (n.t, n.string, n.fret, n.d),
    )
    if not ordered:
        return 1.0
    groups = [
        [FingeringPosition(string=n.string, fret=n.fret, time=n.t) for n in group]
        for _, group in groupby(ordered, key=lambda n: n.t)
    ]
    chord_cost = sum(compute_chord_span_cost(group) for group in groups) / len(groups)
    transitions = [
        max(
            compute_hand_span_cost(a, b, dt=b.time - a.time)
            for a in first
            for b in second
        )
        for first, second in zip(groups, groups[1:])
    ]
    transition_cost = sum(transitions) / len(transitions) if transitions else 0.0
    return float(np.exp(-(chord_cost + transition_cost) * 0.2))


def compute_composite_grpo_reward(
    predicted_notes: Sequence[CanonicalNote] | None,
    ground_truth_notes: Sequence[CanonicalNote],
    malformed_json: bool = False,
    onset_tolerance_sec: float = 0.02,
) -> GRPORewardBreakdown:
    """Calculate the composite GRPO reward combining pitch, onset, ergonomics, and schema validity.

    Formula:
    R = 3.0 * F1_pitch + 2.0 * F1_onset - 4.0 * ErgonomicStrain - 5.0 * I(MalformedJSON)

    Args:
        predicted_notes: Sampled completion note list (or None if JSON parse failed).
        ground_truth_notes: True human-authored target notes.
        malformed_json: True if model generated invalid / unparseable JSON.
        onset_tolerance_sec: Allowed timing tolerance for note onsets (default 20ms).

    Returns:
        GRPORewardBreakdown with individual components and total composite reward.
    """
    if malformed_json or predicted_notes is None:
        score_note_event_onsets(
            [],
            [n.model_dump() for n in ground_truth_notes],
            tolerance_seconds=onset_tolerance_sec,
        )
        return GRPORewardBreakdown(
            pitch_accuracy_reward=0.0,
            onset_f1_reward=0.0,
            biomechanical_reward=0.0,
            schema_reward=0.0,
            malformed_penalty=-5.0,
            total_reward=-5.0,
            onset_tolerance_seconds=onset_tolerance_sec,
        )

    predicted = [n.model_dump() for n in predicted_notes]
    references = [n.model_dump() for n in ground_truth_notes]
    pitch_f1 = score_note_event_onsets(
        predicted, references, tolerance_seconds=onset_tolerance_sec
    )["f1"]
    onset_f1 = score_note_event_onsets(
        predicted,
        references,
        tolerance_seconds=onset_tolerance_sec,
        match_string_fret=False,
    )["f1"]
    bio_reward = compute_biomechanical_reward(predicted_notes)
    ergonomic_strain = 1.0 - bio_reward

    total = (3.0 * pitch_f1) + (2.0 * onset_f1) - (4.0 * ergonomic_strain)

    return GRPORewardBreakdown(
        pitch_accuracy_reward=round(pitch_f1, 4),
        onset_f1_reward=round(onset_f1, 4),
        biomechanical_reward=round(bio_reward, 4),
        schema_reward=1.0,
        malformed_penalty=0.0,
        total_reward=round(total, 4),
        onset_tolerance_seconds=onset_tolerance_sec,
    )


def compute_grpo_advantages(rewards: Sequence[float], eps: float = 1e-6) -> list[float]:
    """Compute normalized group relative advantages across sampled completions."""
    if not rewards:
        return []

    r_array = np.array(rewards, dtype=np.float32)
    mean_r = float(np.mean(r_array))
    std_r = float(np.std(r_array)) + eps

    advantages = (r_array - mean_r) / std_r
    return advantages.tolist()


def compute_grpo_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    kl_weight: float = 0.01,
) -> torch.Tensor:
    """Compute GRPO policy gradient loss with PPO-style clipping and KL regularization.

    Args:
        logprobs: Log-probabilities from active policy tensor shape (G, seq_len).
        old_logprobs: Log-probabilities from the policy that sampled the completions.
        ref_logprobs: Log-probabilities from reference/base model (G, seq_len).
        advantages: Group advantage tensor shape (G,).
        clip_eps: PPO clipping epsilon (default 0.2).
        kl_weight: KL penalty coefficient beta (default 0.01).

    Returns:
        Scalar loss tensor for backward pass.
    """
    ratio = torch.exp(logprobs - old_logprobs)
    adv = advantages.unsqueeze(1) if advantages.ndim == 1 else advantages

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_loss = -torch.min(surr1, surr2).mean()

    # Approximate KL divergence: exp(ref_logp - logp) - (ref_logp - logp) - 1
    kl_div = (
        torch.exp(ref_logprobs - logprobs) - (ref_logprobs - logprobs) - 1.0
    ).mean()
    total_loss = policy_loss + (kl_weight * kl_div)

    return total_loss
