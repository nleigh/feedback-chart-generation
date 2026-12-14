"""Bind generated decoder context to exact windows without inventing targets."""

from __future__ import annotations

from typing import Any

import torch

from src.ml.chord_playability import compact_voicings
from src.training.audiofret_context_factorial import factorial_context_inputs

_PHYSICAL_IMPOSSIBILITY_REASONS = (
    "out_of_range",
    "infeasible_chord",
    "all_matching_strings_used_reused_exact_pitch",
)


def build_chord_groups_and_spans(
    notes: list[dict[str, Any]], *, chord_tol: float = 0.02
) -> tuple[list[list[int]], list[tuple[int, int]]]:
    """Group simultaneous note onsets into exact pitch multisets and index spans."""
    n = len(notes)
    groups: list[list[int]] = [[] for _ in range(n)]
    spans: list[tuple[int, int]] = [(i, i + 1) for i in range(n)]
    i = 0
    while i < n:
        j = i + 1
        t0 = float(notes[i]["start"])
        while j < n and abs(float(notes[j]["start"]) - t0) < chord_tol:
            j += 1
        pitches = [int(notes[k]["pitch"]) for k in range(i, j)]
        for k in range(i, j):
            groups[k] = list(pitches)
            spans[k] = (i, j)
        i = j
    return groups, spans


def physical_fallback_spans(
    notes: list[dict[str, Any]],
    effective_open: tuple[int, ...],
    events: list[dict[str, Any]],
) -> set[tuple[int, int]]:
    """Verify that each reported fallback belongs to a physically impossible chord."""
    groups, spans = build_chord_groups_and_spans(notes)
    verified: set[tuple[int, int]] = set()
    for event in events:
        index = int(event["note_idx"])
        if event.get(
            "reason"
        ) not in _PHYSICAL_IMPOSSIBILITY_REASONS or not 0 <= index < len(notes):
            raise ValueError(f"Unexpected pitch fallback: {event}")
        if spans[index] in verified:
            continue
        if compact_voicings(
            tuple(groups[index]), effective_open, max_fret=24, max_span=24
        ):
            raise ValueError(f"Pitch fallback in a playable chord: {event}")
        verified.add(spans[index])
    return verified


def align_or_mask_unplayable(
    notes: list[dict[str, Any]],
    generated: list[int],
    tokenizer: Any,
    effective_open: tuple[int, ...],
    fallback_events: list[dict[str, Any]],
) -> tuple[list[int], bool]:
    """Align exact-pitch chords and mask unassigned slots in impossible chords."""
    maskable_spans = (
        physical_fallback_spans(notes, effective_open, fallback_events)
        if fallback_events
        else set()
    )
    try:
        return align_generated_tabs(notes, generated, tokenizer, effective_open), True
    except ValueError:
        if not maskable_spans or len(generated) != 2 * len(notes) + 1:
            raise
    pad_id = int(tokenizer.shared_token_to_id["<pad>"])
    tabs = tokenizer.shared_to_decoder_tokens(generated[:-1:2])
    gen_pitches: list[int] = []
    gen_strings: list[int] = []
    for tok in tabs:
        s, f = map(int, tok[4:-1].split(","))
        if not 1 <= s <= len(effective_open) or not 0 <= f <= 24:
            raise ValueError("Generated fingering is out of range")
        gen_pitches.append(int(effective_open[s - 1]) + f)
        gen_strings.append(s)
    aligned = list(generated)
    start = 0
    while start < len(notes):
        stop = start + 1
        while (
            stop < len(notes)
            and abs(float(notes[stop]["start"]) - float(notes[start]["start"])) < 0.02
        ):
            stop += 1
        available = list(range(start, stop))
        used_strings: set[int] = set()
        for i in range(start, stop):
            match = next(
                (
                    j
                    for j in available
                    if gen_pitches[j] == int(notes[i]["pitch"])
                    and gen_strings[j] not in used_strings
                ),
                None,
            )
            if match is not None:
                aligned[2 * i] = generated[2 * match]
                available.remove(match)
                used_strings.add(gen_strings[match])
            else:
                if (start, stop) not in maskable_spans:
                    raise ValueError(
                        "Generated chord lacks a one-to-one pitch assignment"
                    )
                aligned[2 * i] = pad_id
        start = stop
    return aligned, False


def align_generated_tabs(
    notes: list[dict],
    generated: list[int],
    tokenizer: Any,
    effective_open: tuple[int, ...],
) -> list[int]:
    """Permute generated chord TABs into detector order without inventing a note.

    Matching uses only detector onset, pitch and tuning. Missing or duplicate
    assignments fail instead of borrowing reference fingering or fallback frets.
    Duration slots remain unchanged; observed durations are supplied separately.
    """
    if len(generated) != 2 * len(notes) + 1:
        raise ValueError("Generated sequence does not align with detector length")
    tabs = tokenizer.shared_to_decoder_tokens(generated[:-1:2])
    pitches = []
    strings = []
    for token in tabs:
        if not token.startswith("TAB<") or not token.endswith(">"):
            raise ValueError("Expected generated TAB tokens")
        string, fret = map(int, token[4:-1].split(","))
        if not 1 <= string <= len(effective_open) or not 0 <= fret <= 24:
            raise ValueError("Generated fingering is out of range")
        pitches.append(effective_open[string - 1] + fret)
        strings.append(string)
    aligned = list(generated)
    start = 0
    while start < len(notes):
        stop = start + 1
        while (
            stop < len(notes)
            and abs(notes[stop]["start"] - notes[start]["start"]) < 0.02
        ):
            stop += 1
        available = list(range(start, stop))
        used_strings = set()
        for i in range(start, stop):
            match = next(
                (
                    j
                    for j in available
                    if pitches[j] == int(notes[i]["pitch"])
                    and strings[j] not in used_strings
                ),
                None,
            )
            if match is None:
                raise ValueError("Generated chord lacks a one-to-one pitch assignment")
            aligned[2 * i] = generated[2 * match]
            available.remove(match)
            used_strings.add(strings[match])
        start = stop
    return aligned


def attach_generated_history(
    item: dict, frozen: dict, duration_ids: list[int], *, start_id: int, pad_id: int
) -> dict:
    """Reject stale context and attach a decoder-only intervention to a sample."""
    if item["input_ids"] != frozen["input_ids"] or item["labels"] != frozen["labels"]:
        raise ValueError(
            "Generated context does not match this exact input/target window"
        )
    labels = torch.tensor([item["labels"]], dtype=torch.long)
    generated = torch.tensor([frozen["generated"]], dtype=torch.long)
    history = factorial_context_inputs(
        labels,
        generated,
        torch.tensor([duration_ids], dtype=torch.long),
        start_id=start_id,
        pad_id=pad_id,
    )["generated_tab_observed_duration"]
    return dict(item, decoder_input_ids=history[0].tolist())


def collate_generated_history(items: list[dict], *, pad_id: int) -> torch.Tensor:
    """Pad only after each real sequence, leaving all target labels untouched."""
    max_len = max(len(item["labels"]) for item in items)
    histories = torch.full((len(items), max_len), pad_id, dtype=torch.long)
    for i, item in enumerate(items):
        history = item["decoder_input_ids"]
        if len(history) != len(item["labels"]):
            raise ValueError("History and labels must align before batch padding")
        histories[i, : len(history)] = torch.tensor(history, dtype=torch.long)
    return histories
