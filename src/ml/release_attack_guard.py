"""Experimental attack evidence guard for proposed release edits."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence
import numpy as np

from src.ml.crnn_postprocessor import FRAME_DURATION
from src.models.chart import normalize_note_coordinates
from src.models.playability import validate_string_intervals

RELEASE_ATTACK_GUARD_VERSION = "release-attack-guard-v1"


def guard_release_edits(
    original: Sequence[Mapping[str, Any]],
    proposed: Sequence[Mapping[str, Any]],
    onsets: np.ndarray,
    *,
    threshold: float,
    radius_frames: int,
) -> list[dict[str, Any]]:
    """Veto shortening near same-string attack evidence, without rematching.

    Round the proposed ending to its nearest frame, with half ties rounded up.
    Restore the original duration if the clipped inclusive neighborhood contains
    onset evidence at least equal to threshold, or is entirely unobserved.
    Extensions are unchanged. Preserve original metadata and coordinates, taking
    only proposed durations. Both charts must have identical attack coordinates
    and exclusive string intervals. This does not create missing repeated notes.
    """
    if (
        onsets.ndim != 2
        or onsets.shape[1] != 6
        or not len(onsets)
        or not np.isfinite(onsets).all()
        or np.any((onsets < 0) | (onsets > 1))
        or isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 < threshold <= 1
        or isinstance(radius_frames, bool)
        or not isinstance(radius_frames, int)
        or radius_frames < 0
    ):
        raise ValueError("Invalid onset probabilities or attack guard policy")
    before = [normalize_note_coordinates(n) for n in original]
    after = [normalize_note_coordinates(n) for n in proposed]
    if len(before) != len(after) or any(
        any(a[key] != b[key] for key in ("time", "string", "fret"))
        for a, b in zip(before, after)
    ):
        raise ValueError("Release proposals must preserve every attack coordinate")
    validate_string_intervals(before)
    validate_string_intervals(after)
    result = []
    for a, b in zip(before, after):
        updated = dict(a)
        updated["sus"] = b["sus"]
        if a["sus"] - b["sus"] > 0.0001:
            frame = int(math.floor((b["time"] + b["sus"]) / FRAME_DURATION + 0.5))
            start = min(len(onsets), max(0, frame - radius_frames))
            end = min(len(onsets), max(0, frame + radius_frames + 1))
            values = onsets[start:end, a["string"]]
            if not len(values) or float(values.max()) >= threshold:
                updated["sus"] = a["sus"]
        result.append(updated)
    validate_string_intervals(result)
    return result
