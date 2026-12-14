"""Experimental filtering of added segments while preserving original notes."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import numpy as np

from src.ml.crnn_postprocessor import FRAME_DURATION
from src.models.chart import CanonicalNote
from src.models.crnn_contract import canonical_sha256
from src.models.playability import validate_string_intervals


def select_rescued_notes(
    original: list[dict[str, Any]],
    expanded: list[dict[str, Any]],
    frets: np.ndarray,
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    """Keep originals and added segments with sufficient forward fret support.

    Score the chosen fret at the rounded proposed attack frame and up to two
    following frames, clipped only at recording end. Inherited confidence is
    ignored. Expanded notes must contain every original with identical fields;
    both inputs must already satisfy per-string interval constraints.
    """
    if (
        isinstance(threshold, bool)
        or not math.isfinite(threshold)
        or not 0 < threshold <= 1
        or frets.ndim != 3
        or frets.shape[1:] != (6, 20)
        or not len(frets)
        or not np.isfinite(frets).all()
        or np.any((frets < 0) | (frets > 1))
    ):
        raise ValueError("Invalid selective-rescue probabilities or threshold")
    validate_string_intervals(original)
    validate_string_intervals(expanded)
    remaining = Counter(canonical_sha256(note) for note in original)
    output = []
    for raw in expanded:
        note = CanonicalNote.model_validate(raw)
        frame = int(np.floor(note.t / FRAME_DURATION + 0.5))
        if (
            not 0 <= frame < len(frets)
            or not 0 <= note.fret < 20
            or note.t + note.d > len(frets) * FRAME_DURATION + 0.0001
        ):
            raise ValueError("Note is outside captured model coordinates")
        identity = canonical_sha256(raw)
        if remaining[identity]:
            remaining[identity] -= 1
            output.append(dict(raw))
        elif (
            float(frets[frame : frame + 3, note.string, note.fret].mean()) >= threshold
        ):
            output.append(dict(raw))
    if any(remaining.values()):
        raise ValueError("Expanded notes changed or omitted an original")
    output.sort(
        key=lambda raw: (
            CanonicalNote.model_validate(raw).t,
            raw["string"],
            raw["fret"],
        )
    )
    validate_string_intervals(output)
    return output
