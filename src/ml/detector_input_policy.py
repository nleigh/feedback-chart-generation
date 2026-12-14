"""Optional acoustic octave cleanup before string/fret inference."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.ml.lead_tab_refiner import annotate_note_acoustics


def filter_pre_audiofret_octaves(
    notes: list[dict[str, Any]], audio: np.ndarray, sample_rate: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove weak upper octaves only when independent upper partials are absent.

    A simultaneous lower octave alone is insufficient: real octave doublestops
    and bright chords must retain their independently supported upper notes.
    This policy does not use string, fret, song identity or reference notes.
    """
    annotated = annotate_note_acoustics(notes, audio, sample_rate)
    kept = []
    rejected = []
    for index, note in enumerate(annotated):
        bases = [
            other
            for other in annotated
            if int(other["midi"]) == int(note["midi"]) - 12
            and abs(float(other["t"]) - float(note["t"])) <= 0.025
        ]
        h1 = float(note["h1_db"])
        h2 = float(note["h2_db"])
        h3 = float(note["h3_db"])
        ghost = (
            bool(bases)
            and h1 < max(float(base["h1_db"]) for base in bases) - 5.5
            and h2 < min(-50.0, h1 - 12.0)
            and h3 < min(-50.0, h1 - 16.0)
        )
        if ghost:
            rejected.append(dict(note, reason="unsupported_simultaneous_upper_octave"))
        else:
            kept.append(dict(notes[index]))
    return kept, rejected
