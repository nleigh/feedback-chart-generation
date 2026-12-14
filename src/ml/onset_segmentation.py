"""Experimental onset splitting of retained string/fret intervals."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.ml.crnn_postprocessor import FRAME_DURATION
from src.models.chart import normalize_note_coordinates
from src.models.playability import validate_string_intervals


def split_at_onsets(
    notes: list[dict[str, Any]],
    onsets: np.ndarray,
    *,
    threshold: float,
    min_segment_frames: int,
    other_string_margin: float | None = None,
    min_temporal_prominence: float | None = None,
) -> list[dict[str, Any]]:
    """Split intervals at same-string local peaks without changing their union.

    A flat maximum contributes its earlier middle frame. Higher peaks are
    admitted first, ties earlier, with the minimum distance enforced against
    both endpoints and every admitted peak. Metadata is inherited, including
    seed confidence; that confidence does not qualify the new attack.
    An optional margin removes selected splits weaker than another string at
    the same frame. Ties remain eligible on every string; selection is not rerun.
    Temporal prominence optionally requires a dip on both sides within three
    frames. It removes selected boundaries without selecting replacement peaks.
    """
    if (
        onsets.ndim != 2
        or onsets.shape[1] != 6
        or not len(onsets)
        or not np.isfinite(onsets).all()
        or np.any((onsets < 0) | (onsets > 1))
        or isinstance(threshold, bool)
        or not 0 < threshold <= 1
        or isinstance(min_segment_frames, bool)
        or not isinstance(min_segment_frames, int)
        or min_segment_frames < 1
        or (
            other_string_margin is not None
            and (
                isinstance(other_string_margin, bool)
                or not 0 <= other_string_margin <= 1
            )
        )
        or (
            min_temporal_prominence is not None
            and (
                isinstance(min_temporal_prominence, bool)
                or not 0 <= min_temporal_prominence <= 1
            )
        )
    ):
        raise ValueError("Invalid segmentation probabilities or policy")
    normalized = [normalize_note_coordinates(note) for note in notes]
    validate_string_intervals(normalized)
    peaks = {}
    for string in range(6):
        values = onsets[:, string]
        edges = np.flatnonzero(np.r_[True, values[1:] != values[:-1], True])
        candidates = []
        for start, end in zip(edges[:-1], edges[1:]):
            value = float(values[start])
            left = float(values[start - 1]) if start else -1.0
            right = float(values[end]) if end < len(values) else -1.0
            if value >= threshold and value > left and value > right:
                frame = (int(start) + int(end) - 1) // 2
                candidates.append((value, round(frame * FRAME_DURATION, 4)))
        peaks[string] = sorted(candidates, key=lambda pair: (-pair[0], pair[1]))
    output = []
    minimum = min_segment_frames * FRAME_DURATION
    for note in normalized:
        start, end = note["time"], note["time"] + note["sus"]
        if start >= len(onsets) * FRAME_DURATION:
            raise ValueError("Note starts outside the onset recording")
        boundaries = [start, end]
        for _, time in peaks[note["string"]]:
            if start < time < end and all(
                abs(time - boundary) >= minimum - 0.0001 for boundary in boundaries
            ):
                boundaries.append(time)
        if other_string_margin is not None:
            accepted = [start, end]
            for time in boundaries[2:]:
                frame = min(len(onsets) - 1, int(np.floor(time / FRAME_DURATION + 0.5)))
                strengths = onsets[frame]
                others = np.delete(strengths, note["string"])
                if float(strengths[note["string"]]) + other_string_margin >= float(
                    others.max()
                ):
                    accepted.append(time)
            boundaries = accepted
        if min_temporal_prominence is not None:
            accepted = [start, end]
            values = onsets[:, note["string"]]
            for time in boundaries[2:]:
                frame = min(len(onsets) - 1, int(np.floor(time / FRAME_DURATION + 0.5)))
                left = values[max(0, frame - 3) : frame]
                right = values[frame + 1 : frame + 4]
                if not len(left) or not len(right):
                    continue
                prominence = float(values[frame]) - max(
                    float(left.min()), float(right.min())
                )
                if prominence >= min_temporal_prominence:
                    accepted.append(time)
            boundaries = accepted
        if len(boundaries) == 2:
            output.append(dict(note))
            continue
        boundaries.sort()
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            output.append({**note, "time": left, "sus": right - left})
    output.sort(key=lambda note: (note["time"], note["string"], note["fret"]))
    validate_string_intervals(output)
    return output
