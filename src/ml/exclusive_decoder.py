"""Exclusive string/fret decoding shared by diagnostic evaluations."""

from __future__ import annotations

import numpy as np

from src.ml.crnn_postprocessor import FRAME_DURATION, _merge_adjacent_notes
from src.models.playability import validate_string_intervals


def decode_exclusive(
    probabilities: np.ndarray, threshold: float, merge_gap_frames: int = 0
) -> list[dict]:
    """Select one active fret per string/frame and join consecutive selections."""
    if (
        probabilities.ndim != 3
        or probabilities.shape[1:] != (6, 20)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or isinstance(threshold, bool)
        or not 0 < threshold <= 1
        or isinstance(merge_gap_frames, bool)
        or merge_gap_frames not in (0, 2)
    ):
        raise ValueError("Invalid exclusive-decoder probabilities or policy")
    if not len(probabilities):
        return []
    winners = probabilities.argmax(axis=2)
    active = probabilities.max(axis=2) >= threshold
    notes = []
    for string in range(6):
        selected = np.where(active[:, string], winners[:, string], -1)
        boundaries = np.flatnonzero(np.r_[True, selected[1:] != selected[:-1], True])
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            fret = int(selected[start])
            if fret < 0:
                continue
            start_time = round(int(start) * FRAME_DURATION, 4)
            end_time = round(int(end) * FRAME_DURATION, 4)
            notes.append(
                {
                    "time": start_time,
                    "string": string,
                    "fret": fret,
                    "sus": round(end_time - start_time, 4),
                    "confidence": round(float(probabilities[start, string, fret]), 4),
                }
            )
    notes = _merge_adjacent_notes(notes, merge_gap_frames)
    notes.sort(key=lambda note: (note["time"], note["string"], note["fret"]))
    validate_string_intervals(notes)
    return notes
