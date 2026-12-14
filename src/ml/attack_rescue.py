"""Experimental attack-head selection of added segments with original identity intact."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import numpy as np

from src.ml.crnn_postprocessor import FRAME_DURATION
from src.models.chart import CanonicalNote
from src.models.crnn_contract import canonical_sha256
from src.models.playability import validate_string_intervals


def select_attack_rescued_notes(
    original: list[dict[str, Any]],
    expanded: list[dict[str, Any]],
    attacks: np.ndarray,
    *,
    threshold: float,
) -> list[dict[str, Any]]:
    """Keep originals and additions with a unique same-string attack winner.

    Score only the rounded proposed start frame. The chosen fret must reach
    the threshold and strictly exceed every competing fret on that string.
    Ties are rejected; different strings are independent. Inherited confidence
    is ignored. Expanded notes must contain every original with identical fields;
    both inputs must already satisfy per-string interval constraints.
    """
    if (
        isinstance(threshold, bool)
        or not math.isfinite(threshold)
        or not 0 < threshold <= 1
        or attacks.ndim != 3
        or attacks.shape[1:] != (6, 20)
        or not len(attacks)
        or not np.isfinite(attacks).all()
        or np.any((attacks < 0) | (attacks > 1))
    ):
        raise ValueError("Invalid attack-rescue probabilities or threshold")
    validate_string_intervals(original)
    validate_string_intervals(expanded)
    remaining = Counter(canonical_sha256(note) for note in original)
    output = []
    for raw in expanded:
        note = CanonicalNote.model_validate(raw)
        frame = int(np.floor(note.t / FRAME_DURATION + 0.5))
        if (
            not 0 <= frame < len(attacks)
            or not 0 <= note.fret < 20
            or note.t + note.d > len(attacks) * FRAME_DURATION + 0.0001
        ):
            raise ValueError("Note is outside captured model coordinates")
        identity = canonical_sha256(raw)
        if remaining[identity]:
            remaining[identity] -= 1
            output.append(dict(raw))
        elif float(attacks[frame, note.string, note.fret]) >= threshold and float(
            attacks[frame, note.string, note.fret]
        ) > float(np.delete(attacks[frame, note.string], note.fret).max()):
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
