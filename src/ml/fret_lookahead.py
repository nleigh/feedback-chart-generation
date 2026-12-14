"""Experimental fret refinement at fixed predicted attack coordinates."""

from __future__ import annotations

import numpy as np

from src.ml.crnn_postprocessor import FRAME_DURATION
from src.models.chart import normalize_note_coordinates
from src.models.playability import validate_string_intervals


def refine_attack_frets(
    notes: list[dict], frets: np.ndarray, *, offset: int
) -> list[dict]:
    """Use a later in-note fret winner without moving or extending any event.

    Short notes, low-confidence samples and samples outside the recording retain
    their original fret. This offline experiment does not consume references.
    """
    if (
        isinstance(offset, bool)
        or offset not in (1, 2)
        or not isinstance(offset, int)
        or frets.ndim != 3
        or frets.shape[1:] != (6, 20)
        or not np.isfinite(frets).all()
        or np.any((frets < 0) | (frets > 1))
    ):
        raise ValueError("Invalid look-ahead offset or fret probabilities")
    result = [normalize_note_coordinates(note) for note in notes]
    validate_string_intervals(result)
    for note in result:
        center = int(np.floor(note["time"] / FRAME_DURATION + 0.5))
        if not 0 <= center < len(frets):
            raise ValueError("Predicted attack lies outside the recording")
        frame = center + offset
        if frame >= len(frets) or frame * FRAME_DURATION >= note["time"] + note["sus"]:
            continue
        values = frets[frame, note["string"]]
        winner = int(values.argmax())
        if values[winner] < 0.5 or winner == note["fret"]:
            continue
        note["fret"] = winner
        note["confidence"] = round(float(values[winner]), 4)
        if "expectedMidi" in note:
            note["expectedMidi"] = None
    validate_string_intervals(result)
    return result
