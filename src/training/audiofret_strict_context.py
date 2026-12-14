"""Experimental detector-bound context constraints; never relax pitch identity."""

from __future__ import annotations

from typing import Any

import torch

from src.ml.chord_playability import compact_voicings


def detector_groups(notes: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Use the production onset-group rule, anchored to each group's first note."""
    groups = []
    start = 0
    while start < len(notes):
        stop = start + 1
        while (
            stop < len(notes)
            and abs(notes[stop]["start"] - notes[start]["start"]) < 0.02
        ):
            stop += 1
        groups.append((start, stop))
        start = stop
    return groups


def _max_feasible_indices(
    pitches: tuple[int, ...],
    opened: tuple[int, ...],
    vocabulary: dict[str, int],
    max_span: int,
) -> tuple[int, ...]:
    """Match the most detector events to strings within any admissible fret box."""
    placements = [
        [
            (s, pitch - op)
            for s, op in enumerate(opened)
            if 0 <= pitch - op <= 24 and f"TAB<{s + 1},{pitch - op}>" in vocabulary
        ]
        for pitch in pitches
    ]
    best: tuple[int, ...] = ()
    for low in sorted(
        {f for choices in placements for _, f in choices if f > 0} or {0}
    ):
        used_strings: dict[int, tuple[int, ...]] = {0: ()}
        for index, choices in enumerate(placements):
            for mask, indices in tuple(used_strings.items()):
                for string, fret in choices:
                    bit = 1 << string
                    if mask & bit or (fret != 0 and not low <= fret <= low + max_span):
                        continue
                    combined = mask | bit
                    picked = (*indices, index)
                    if combined not in used_strings or picked < used_strings[combined]:
                        used_strings[combined] = picked
        best = min(
            best, *used_strings.values(), key=lambda indices: (-len(indices), indices)
        )
    return best


class StrictDetectorContext:
    """Force observed duration tokens and exact-pitch, jointly feasible chords.

    This research processor follows detector order, retains duplicate pitches,
    and rejects impossible groups before generation. It never reads target frets.
    Prefix feasibility prevents an early string choice from blocking later tones.
    """

    def __init__(
        self,
        notes: list[dict[str, Any]],
        tokenizer: Any,
        effective_open: tuple[int, ...],
        *,
        max_span: int = 5,
        infeasible_policy: str = "reject",
    ) -> None:
        if infeasible_policy not in {"reject", "abstain", "retain_feasible"}:
            raise ValueError("Unknown infeasible context policy")
        self.eos = tokenizer.shared_token_to_id["<eos>"]
        self.pad = tokenizer.shared_token_to_id["<pad>"]
        self.count = len(notes)
        self.groups = detector_groups(notes)
        self.by_note: dict[int, tuple[list[int], list[tuple[int, ...]]]] = {}
        self.abstentions: dict[int, str] = {}
        self.durations: list[int] = []
        for start, stop in self.groups:
            indices = list(range(start, stop))
            if infeasible_policy != "reject":
                for i in indices:
                    if not compact_voicings(
                        (int(notes[i]["pitch"]),), effective_open, max_fret=24
                    ):
                        self.abstentions[i] = "out_of_range"
                indices = [i for i in indices if i not in self.abstentions]
            pitches = tuple(int(notes[i]["pitch"]) for i in indices)
            tokens = self._tab_assignments(
                pitches, tokenizer.shared_token_to_id, effective_open, max_span
            )
            if not tokens:
                if infeasible_policy == "reject":
                    raise ValueError(
                        f"No exact-pitch chord assignment at detector notes {start}:{stop}: {pitches}"
                    )
                reason = (
                    "polyphony_exceeds_strings"
                    if len(indices) > 6
                    else "no_joint_assignment"
                )
                retained = (
                    _max_feasible_indices(
                        pitches, effective_open, tokenizer.shared_token_to_id, max_span
                    )
                    if infeasible_policy == "retain_feasible"
                    else ()
                )
                retained_indices = {indices[j] for j in retained}
                self.abstentions.update(
                    {i: reason for i in indices if i not in retained_indices}
                )
                indices = [indices[j] for j in retained]
                if retained:
                    tokens = self._tab_assignments(
                        tuple(pitches[j] for j in retained),
                        tokenizer.shared_token_to_id,
                        effective_open,
                        max_span,
                    )
            for i in range(start, stop):
                self.by_note[i] = (indices, tokens)
                duration = (
                    0
                    if i + 1 < stop
                    else max(
                        100,
                        min(5000, int(round(float(notes[i]["duration"]) * 10)) * 100),
                    )
                )
                self.durations.append(
                    tokenizer.shared_token_to_id[f"TIME_SHIFT<{duration}>"]
                )

    @staticmethod
    def _tab_assignments(
        pitches: tuple[int, ...],
        vocabulary: dict[str, int],
        opened: tuple[int, ...],
        max_span: int,
    ) -> list[tuple[int, ...]]:
        tokens = []
        for assignment in compact_voicings(
            pitches, opened, max_fret=24, max_span=max_span
        ):
            names = [f"TAB<{s + 1},{f}>" for s, f in assignment]
            if all(name in vocabulary for name in names):
                tokens.append(tuple(vocabulary[name] for name in names))
        return tokens

    def allowed(self, prefix: list[int]) -> list[int]:
        """Return valid next IDs after the decoder-start token, or reject corruption."""
        if not prefix:
            raise ValueError("Decoder prefix requires a start token")
        generated = prefix[1:]
        if len(generated) > self.count * 2:
            if generated[self.count * 2] != self.eos:
                raise ValueError("Decoder failed to terminate at detector length")
            return [self.pad]
        index, is_duration = divmod(len(generated), 2)
        if index == self.count:
            return [self.eos]
        if index in self.abstentions:
            if is_duration and generated[-1] != self.pad:
                raise ValueError(
                    "Unvoiced context must contain its declared pad marker"
                )
            return [self.durations[index]] if is_duration else [self.pad]
        indices, candidates = self.by_note[index]
        chord_prefix = tuple(
            generated[2 * i] for i in indices if 2 * i < len(generated)
        )
        candidates = [c for c in candidates if c[: len(chord_prefix)] == chord_prefix]
        if not candidates:
            raise ValueError("Decoder prefix violates exact-pitch chord feasibility")
        if is_duration:
            return [self.durations[index]]
        return sorted({c[indices.index(index)] for c in candidates})

    def validate(self, generated: list[int]) -> None:
        """Validate exact assignments and explicit abstentions without conflating them."""
        if len(generated) != self.count * 2 + 1 or generated[-1] != self.eos:
            raise ValueError("Context length or EOS differs from detector events")
        prefix = [self.pad]
        for token in generated:
            if token not in self.allowed(prefix):
                raise ValueError(
                    "Context violates pitch, duration or abstention contract"
                )
            prefix.append(token)

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Apply hard masks compatible with Hugging Face generation processors."""
        masked = torch.full_like(scores, float("-inf"))
        for row, prefix in enumerate(input_ids.tolist()):
            allowed = self.allowed(prefix)
            masked[row, allowed] = scores[row, allowed]
            if not torch.isfinite(masked[row]).any():
                raise ValueError("No finite score for an exact-pitch continuation")
        return masked
