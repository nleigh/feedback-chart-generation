"""Experimental confidence-only refinement of decoded note ends."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.ml.crnn_postprocessor import FRAME_DURATION
from src.models.chart import CanonicalNote, NOTE_ALIASES


def trim_low_confidence_ends(
    notes: list[dict[str, Any]], frets: np.ndarray, *, threshold: float, max_frames: int
) -> list[dict[str, Any]]:
    """Shorten contiguous low-confidence tails without moving attacks or pitch.

    Keep at least one occupied frame and preserve all non-duration fields. This
    experimental operation uses predicted probabilities only, never references.
    """
    if (
        isinstance(threshold, bool)
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
        or isinstance(max_frames, bool)
        or not isinstance(max_frames, int)
        or max_frames < 0
        or frets.ndim != 3
        or frets.shape[1:] != (6, 20)
        or not np.isfinite(frets).all()
        or np.any((frets < 0) | (frets > 1))
    ):
        raise ValueError("Require valid probabilities, threshold and frame limit")
    result = []
    for raw in notes:
        note = CanonicalNote.model_validate(raw)
        if note.fret >= 20:
            raise ValueError("Note fret exceeds the captured model head")
        updated = dict(raw)
        start = int(math.floor(note.t / FRAME_DURATION + 0.5))
        end = min(len(frets), int(math.floor((note.t + note.d) / FRAME_DURATION + 0.5)))
        trimmed = 0
        while (
            trimmed < max_frames
            and end > start + 1
            and frets[end - 1, note.string, note.fret] < threshold
        ):
            end -= 1
            trimmed += 1
        if trimmed:
            duration = round(min(note.d, max(0.0, end * FRAME_DURATION - note.t)), 4)
            for key in [key for key in NOTE_ALIASES["d"] if key in updated] or ["sus"]:
                updated[key] = duration
        result.append(updated)
    return result
