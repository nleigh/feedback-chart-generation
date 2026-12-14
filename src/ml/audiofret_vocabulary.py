"""Generate the lexical order used by the native V3 shared embedding table."""

from __future__ import annotations


def note_vocabularies(
    special: tuple[str, ...],
) -> tuple[dict[str, int], dict[str, int]]:
    """Build deterministic event alphabets for native AudioFret inference.

    The native tokenizer assigns the special prefix first, then traverses the
    encoder and decoder keys in order. Only shared IDs index the model.
    """
    times = [f"TIME_SHIFT<{ms}>" for ms in range(0, 5001, 100)]
    pitches = [
        f"NOTE_{edge}<{pitch}>" for edge in ("ON", "OFF") for pitch in range(128)
    ]
    positions = [
        f"TAB<{string},{fret}>" for string in range(1, 7) for fret in range(25)
    ]

    def table(events: list[str]) -> dict[str, int]:
        return {
            token: index
            for index, token in enumerate(sorted([*special, *times, *events]))
        }

    return table(pitches), table(positions)
