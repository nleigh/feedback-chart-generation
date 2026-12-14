"""Guitar audio DSP augmentations and fret-equivalence pitch shifting."""

from __future__ import annotations

import random
from typing import Sequence

import torch

from src.models.chart import CanonicalNote

# Standard E tuning base MIDI pitches: (E2, A2, D3, G3, B3, E4)
STRING_BASE_MIDI = [40, 45, 50, 55, 59, 64]


def apply_overdrive(audio: torch.Tensor, drive: float = 2.0) -> torch.Tensor:
    """Apply soft-clipping overdrive saturation bounded to [-1.0, 1.0]."""
    return torch.clamp(torch.tanh(audio * drive), -1.0, 1.0)


def find_pitch_equivalent_fingerings(string: int, fret: int) -> list[tuple[int, int]]:
    """Return all valid (string, fret) positions matching the exact MIDI pitch."""
    if not (0 <= string < len(STRING_BASE_MIDI)):
        raise ValueError(
            f"Invalid string {string}, expected 0..{len(STRING_BASE_MIDI) - 1}"
        )
    if not (0 <= fret <= 24):
        raise ValueError(f"Invalid fret {fret}, expected 0..24")

    target_midi = STRING_BASE_MIDI[string] + fret
    equivalents: list[tuple[int, int]] = []

    for s_idx, base_midi in enumerate(STRING_BASE_MIDI):
        f_idx = target_midi - base_midi
        if 0 <= f_idx <= 24:
            equivalents.append((s_idx, f_idx))

    return equivalents


def augment_fret_equivalences(
    notes: Sequence[CanonicalNote], p: float = 0.5
) -> list[CanonicalNote]:
    """Augment note fingerings by probabilistically selecting equivalent string/fret combinations."""
    augmented: list[CanonicalNote] = []

    for note in notes:
        if random.random() < p:
            equivs = find_pitch_equivalent_fingerings(note.string, note.fret)
            if equivs:
                new_string, new_fret = random.choice(equivs)
                augmented.append(
                    CanonicalNote(
                        t=note.t,
                        d=note.d,
                        string=new_string,
                        fret=new_fret,
                        expectedMidi=note.expectedMidi,
                        techniques=note.techniques,
                    )
                )
                continue

        augmented.append(note)

    return augmented
