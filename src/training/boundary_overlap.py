"""Continuous activity inside diagnostic frame regions, independent of pitch."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from src.models.chart import CanonicalNote
from src.training.interval_metrics import _intersection, _union


def profile_boundary_overlap(
    predictions: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    selected: np.ndarray,
    *,
    frame_duration: float,
) -> dict[str, float | int]:
    """Partition predicted continuous time inside selected half-open frame cells.

    All strings are unioned to measure any-reference activity rather than pitch
    correctness. Overlapping notes are counted once. Zero-duration events have
    no continuous coverage even when the rasterizer assigns them a frame.
    """
    if (
        selected.ndim != 1
        or selected.dtype != np.bool_
        or isinstance(frame_duration, bool)
        or not math.isfinite(frame_duration)
        or frame_duration <= 0
    ):
        raise ValueError("Require a boolean frame mask and positive frame duration")
    end_time = len(selected) * frame_duration
    groups = []
    for values in (predictions, references):
        notes = [CanonicalNote.model_validate(dict(value)) for value in values]
        groups.append(
            _union(
                [
                    (note.t, min(note.t + note.d, end_time))
                    for note in notes
                    if note.t < end_time
                ]
            )
        )
    edges = np.diff(np.r_[False, selected, False].astype(np.int8))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    cells = [
        (int(start) * frame_duration, int(end) * frame_duration)
        for start, end in zip(starts, ends)
    ]
    clipped = _union(
        [
            (max(start, left), min(end, right))
            for start, end in groups[0]
            for left, right in cells
            if min(end, right) > max(start, left)
        ]
    )
    predicted_seconds = sum(end - start for start, end in clipped)
    overlap = _intersection(clipped, groups[1])
    return {
        "selected_frames": int(selected.sum()),
        "selected_frame_seconds": int(selected.sum()) * frame_duration,
        "predicted_seconds": predicted_seconds,
        "reference_overlap_seconds": overlap,
        "unreferenced_seconds": max(0.0, predicted_seconds - overlap),
    }
