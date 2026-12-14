"""Differentiable playability auxiliary losses for AudioFret TAB decoding.

Implements the T-R26-2 physics-prior auxiliary terms on top of the decoder
cross-entropy (Noise2Fret, arXiv:2608.30854): expected active fret error,
soft 6-string activity, and a chord span hinge. Circle-of-Fifths loss is
deliberately absent because Noise2Fret Table 2 showed it degrades standalone
Tab F1 (0.740 -> 0.722).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import torch
import torch.nn.functional as F

PLAYABILITY_AUX_VERSION = "playability-aux-v1"
DEFAULT_TEMPERATURE = 1.0
DEFAULT_MAX_FRET_SPAN = 5.0
DEFAULT_HUBER_DELTA = 1.0
_PROB_EPSILON = 1e-12


def build_tab_token_table(
    token_to_id: Mapping[str, int],
) -> dict[int, tuple[int, int]]:
    """Parse ``TAB<s,f>`` decoder tokens into a token-id -> (string, fret) table.

    Args:
        token_to_id: Mapping from vocabulary token strings to token ids.

    Returns:
        Dictionary mapping each ``TAB<s,f>`` token id to its ``(string, fret)``
        coordinates in tokenizer order (strings may be 1-indexed).

    Raises:
        ValueError: If the vocabulary contains no parsable ``TAB<s,f>`` tokens.
    """
    table: dict[int, tuple[int, int]] = {}
    for token, token_id in token_to_id.items():
        if token.startswith("TAB<") and token.endswith(">"):
            parts = token[4:-1].split(",")
            if len(parts) != 2:
                continue
            try:
                string, fret = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            table[int(token_id)] = (string, fret)
    if not table:
        raise ValueError("Vocabulary contains no TAB<s,f> tokens")
    return table


def _validate_positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def tab_subspace_probabilities(
    logits: torch.Tensor,
    tab_token_ids: Sequence[int],
    *,
    temperature: float = DEFAULT_TEMPERATURE,
) -> torch.Tensor:
    """Temperature-scaled softmax restricted to the ``TAB<s,f>`` subspace.

    Args:
        logits: Decoder logits of shape ``[batch, positions, vocab]``.
        tab_token_ids: Token ids of the ``TAB<s,f>`` vocabulary entries.
        temperature: Softmax temperature (must be finite and positive).

    Returns:
        Probabilities of shape ``[batch, positions, len(tab_token_ids)]`` in
        ascending token-id order, summing to one along the last axis.

    Raises:
        ValueError: If logits are not rank 3, the subspace is empty, or any
            token id exceeds the vocabulary dimension.
    """
    if logits.ndim != 3:
        raise ValueError("Logits must have shape [batch, positions, vocab]")
    temperature = _validate_positive_finite(temperature, "temperature")
    ids = sorted({int(token_id) for token_id in tab_token_ids})
    if not ids:
        raise ValueError("TAB token subspace cannot be empty")
    if ids[-1] >= logits.shape[-1]:
        raise ValueError("TAB token ids exceed the logits vocabulary dimension")
    index = torch.tensor(ids, dtype=torch.long, device=logits.device)
    sub = logits.index_select(-1, index).float() / temperature
    return torch.softmax(sub, dim=-1)


def _position_targets(
    labels: torch.Tensor,
    tab_ids: torch.Tensor,
    strings: torch.Tensor,
    frets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map decoder labels onto per-position TAB validity, string, and fret."""
    vocab = max(int(tab_ids[-1]) + 1, int(labels.max().item()) + 1)
    string_lookup = torch.zeros(vocab, dtype=torch.long, device=labels.device)
    fret_lookup = torch.zeros(vocab, dtype=torch.long, device=labels.device)
    tab_lookup = torch.zeros(vocab, dtype=torch.bool, device=labels.device)
    string_lookup[tab_ids] = strings
    fret_lookup[tab_ids] = frets
    tab_lookup[tab_ids] = True
    clamped = labels.clamp(min=0)
    is_tab = tab_lookup[clamped] & (labels >= 0)
    return is_tab, string_lookup[clamped], fret_lookup[clamped]


def playability_aux_loss(
    logits: torch.Tensor,
    *,
    tab_token_info: Mapping[int, tuple[int, int]],
    labels: torch.Tensor,
    chord_cluster_ids: torch.Tensor | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_fret_span: float = DEFAULT_MAX_FRET_SPAN,
    huber_delta: float = DEFAULT_HUBER_DELTA,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Score decoder logits against guitar-playability physics priors.

    Computes three differentiable auxiliary terms at every decoder position
    whose label is a ``TAB<s,f>`` token:

    - ``expected_active_fret_error``: Huber distance between the expected
      non-open fret ``sum p~(s,f) * f`` (renormalized over fretted tokens) and
      the ground-truth fret for fretted notes.
    - ``soft_string_activity``: ``1 - SoftJaccard`` between the predicted
      per-string activity ``sum_f p(s,f)`` and the one-hot ground-truth string.
    - ``chord_span_hinge``: relative hinge over the expected-fret span of each
      simultaneous chord cluster with at least two fretted notes; zero for
      spans at or below ``max_fret_span``.

    Args:
        logits: Decoder logits of shape ``[batch, positions, vocab]``; cast to
            float32 internally so the priors stay stable under bf16 autocast.
        tab_token_info: Mapping of ``TAB<s,f>`` token id to ``(string, fret)``.
        labels: Decoder labels of shape ``[batch, positions]`` using ``-100``
            for positions that carry no supervised TAB token.
        chord_cluster_ids: Optional ``[batch, positions]`` tensor tagging
            simultaneous chord members with a nonnegative cluster id and every
            other position with ``-1``.
        temperature: Softmax temperature over the TAB subspace.
        max_fret_span: Playable chord span budget ``M_span`` in frets.
        huber_delta: Huber transition point for the fret error term.

    Returns:
        Tuple of the summed auxiliary loss (scalar, differentiable wrt
        ``logits``) and a dict of the three named component terms.

    Raises:
        ValueError: If shapes, labels, temperatures, spans, or the token table
            are invalid.
    """
    temperature = _validate_positive_finite(temperature, "temperature")
    max_fret_span = _validate_positive_finite(max_fret_span, "max_fret_span")
    huber_delta = _validate_positive_finite(huber_delta, "huber_delta")
    if logits.ndim != 3:
        raise ValueError("Logits must have shape [batch, positions, vocab]")
    if labels.shape != logits.shape[:2]:
        raise ValueError("Labels must align with the [batch, positions] logits axes")
    if not tab_token_info:
        raise ValueError("tab_token_info cannot be empty")
    tab_ids = sorted(int(token_id) for token_id in tab_token_info)
    if tab_ids[-1] >= logits.shape[-1]:
        raise ValueError("TAB token ids exceed the logits vocabulary dimension")
    if chord_cluster_ids is not None:
        if chord_cluster_ids.shape != logits.shape[:2]:
            raise ValueError("chord_cluster_ids must align with the logits axes")
        if chord_cluster_ids.dtype not in (torch.long, torch.int32, torch.int64):
            raise ValueError("chord_cluster_ids must be an integer tensor")

    device = logits.device
    index = torch.tensor(tab_ids, dtype=torch.long, device=device)
    coordinates = [tab_token_info[token_id] for token_id in tab_ids]
    strings = torch.tensor([c[0] for c in coordinates], dtype=torch.long, device=device)
    frets = torch.tensor([c[1] for c in coordinates], dtype=torch.long, device=device)

    logits32 = logits.float()
    sub = logits32.index_select(-1, index) / temperature
    probs = torch.softmax(sub, dim=-1)

    is_tab, target_string, target_fret = _position_targets(
        labels, index, strings, frets
    )
    batch, positions = logits.shape[:2]
    zero = logits32.sum() * 0.0

    fretted_columns = frets > 0
    fretted_probs = probs[..., fretted_columns]
    renorm = fretted_probs.sum(dim=-1, keepdim=True).clamp_min(_PROB_EPSILON)
    weighted_frets = (fretted_probs * frets[fretted_columns].float()).sum(dim=-1)
    f_hat = weighted_frets / renorm.squeeze(-1)

    fretted_valid = is_tab & (target_fret > 0)
    if fretted_valid.any():
        error = f_hat[fretted_valid] - target_fret[fretted_valid].float()
        l_pos = F.smooth_l1_loss(
            error, torch.zeros_like(error), beta=huber_delta, reduction="mean"
        )
    else:
        l_pos = zero

    unique_strings = sorted(set(int(s) for s in strings.tolist()))
    string_slot = {value: slot for slot, value in enumerate(unique_strings)}
    column_slot = torch.tensor(
        [string_slot[tab_token_info[t][0]] for t in tab_ids],
        dtype=torch.long,
        device=device,
    )
    one_hot = F.one_hot(column_slot, num_classes=len(unique_strings)).float()
    a_hat = torch.einsum("blt,ts->bls", probs, one_hot)
    a_star = torch.zeros(
        batch, positions, len(unique_strings), dtype=torch.float32, device=device
    )
    if is_tab.any():
        rows = torch.arange(batch, device=device).unsqueeze(1).expand(batch, positions)
        cols = (
            torch.arange(positions, device=device).unsqueeze(0).expand(batch, positions)
        )
        target_slots = torch.tensor(
            [string_slot.get(int(s), -1) for s in target_string.reshape(-1).tolist()],
            dtype=torch.long,
            device=device,
        ).reshape(batch, positions)
        slot_ok = is_tab & (target_slots >= 0)
        a_star[rows[slot_ok], cols[slot_ok], target_slots[slot_ok]] = 1.0
    intersection = torch.minimum(a_hat, a_star).sum(dim=-1)
    union = torch.maximum(a_hat, a_star).sum(dim=-1)
    jaccard = intersection / union.clamp_min(_PROB_EPSILON)
    string_loss = (1.0 - jaccard)[is_tab]
    l_str = string_loss.mean() if string_loss.numel() else zero

    if (
        chord_cluster_ids is not None
        and (chord_cluster_ids >= 0).any()
        and is_tab.any()
    ):
        span_members = (chord_cluster_ids >= 0) & is_tab & (target_fret > 0)
        per_row = int(chord_cluster_ids.max().item()) + 1
        row_offsets = (
            torch.arange(batch, device=device, dtype=torch.long).unsqueeze(1) * per_row
        )
        global_ids = chord_cluster_ids.long().clamp(min=0) + row_offsets
        cluster_count = batch * per_row
        member = span_members.reshape(-1)
        if member.any():
            cluster_index = global_ids.reshape(-1)[member]
            expected = f_hat.reshape(-1)[member]
            c_max = torch.full(
                (cluster_count,), float("-inf"), device=device
            ).scatter_reduce(0, cluster_index, expected, reduce="amax")
            c_min = torch.full(
                (cluster_count,), float("inf"), device=device
            ).scatter_reduce(0, cluster_index, expected, reduce="amin")
            counts = torch.zeros(cluster_count, device=device).scatter_add(
                0, cluster_index, torch.ones_like(expected)
            )
            eligible = counts >= 2
            if eligible.any():
                span = c_max[eligible] - c_min[eligible]
                hinge = (span - max_fret_span).clamp_min(0.0) / max_fret_span
                l_span = hinge.mean()
            else:
                l_span = zero
        else:
            l_span = zero
    else:
        l_span = zero

    components = {
        "expected_active_fret_error": l_pos,
        "soft_string_activity": l_str,
        "chord_span_hinge": l_span,
    }
    return l_pos + l_str + l_span, components
