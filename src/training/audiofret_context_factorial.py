"""Separate masked fingering history from detector-observed duration history."""

from __future__ import annotations

import torch

from src.training.audiofret_decoder_context import decoder_context_inputs


def factorial_context_inputs(
    labels: torch.Tensor,
    generated: torch.Tensor,
    observed_durations: torch.Tensor,
    *,
    start_id: int,
    pad_id: int,
) -> dict[str, torch.Tensor]:
    """Construct five interventions without altering known history or loss labels.

    Inputs describe one unpadded sequence of TAB/duration pairs plus EOS.
    Observed durations contain one decoder-vocabulary token per detector note.
    """
    if labels.ndim != 2 or labels.shape[0] != 1 or labels.shape[1] % 2 != 1:
        raise ValueError("Expected one unpadded alternating sequence ending in EOS")
    if observed_durations.shape != (1, (labels.shape[1] - 1) // 2):
        raise ValueError("Observed durations must align with detector notes")
    if (observed_durations < 0).any() or labels[0, -1] < 0:
        raise ValueError("Durations and EOS must be real token IDs")
    if not torch.equal(labels[:, :-1:2] == -100, labels[:, 1:-1:2] == -100):
        raise ValueError("Unknown notes must mask both TAB and duration targets")
    padded, filled = decoder_context_inputs(
        labels, generated, start_id=start_id, pad_id=pad_id
    )
    tab = torch.full_like(generated, pad_id)
    tab[:, :-1:2] = generated[:, :-1:2]
    duration = torch.full_like(generated, pad_id)
    duration[:, 1:-1:2] = observed_durations
    combined = tab.clone()
    combined[:, 1:-1:2] = observed_durations
    result = {"pad": padded, "generated_both": filled}
    for name, tokens in (
        ("generated_tab", tab),
        ("observed_duration", duration),
        ("generated_tab_observed_duration", combined),
    ):
        _, result[name] = decoder_context_inputs(
            labels, tokens, start_id=start_id, pad_id=pad_id
        )
    return result
