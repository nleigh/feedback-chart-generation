"""Open-string pitches in low-to-high order, before offsets or capo."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

STANDARD_OPEN_MIDI: Final[tuple[int, ...]] = (40, 45, 50, 55, 59, 64)
BASS_STANDARD_OPEN_MIDI: Final[tuple[int, ...]] = (28, 33, 38, 43)


def base_open_midi(string_count: int) -> tuple[int, ...]:
    """Return standard open-string MIDI pitches for 4-string bass or 6-string guitar."""
    if string_count == 4:
        return BASS_STANDARD_OPEN_MIDI
    if string_count == 6:
        return STANDARD_OPEN_MIDI
    raise ValueError(f"Expected four or six strings, got {string_count}")


def resolve_open_midi(
    tuning: Sequence[int] | None,
    capo: int = 0,
    *,
    is_bass: bool = False,
) -> tuple[list[int], list[int]]:
    """Resolve normalized tuning offsets and effective open-string MIDI pitches."""
    expected = (
        4
        if is_bass
        else (4 if isinstance(tuning, Sequence) and len(tuning) == 4 else 6)
    )
    base = base_open_midi(expected)
    offsets = (
        [int(shift) for shift in tuning]
        if isinstance(tuning, Sequence) and len(tuning) == expected
        else [0] * expected
    )
    open_midi = [
        pitch + shift + int(capo) for pitch, shift in zip(base, offsets, strict=True)
    ]
    return offsets, open_midi
