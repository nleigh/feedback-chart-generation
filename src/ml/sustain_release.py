"""Experimental release adjustment constrained by fret activity."""

from __future__ import annotations

from collections import defaultdict, deque
import math
from typing import Any, Mapping, Sequence
import numpy as np

from src.ml.crnn_postprocessor import FRAME_DURATION
from src.ml.release_pulses import select_release_pulses
from src.models.chart import normalize_note_coordinates
from src.models.playability import validate_string_intervals
from src.training.metrics import _match_sorted_onsets

SUSTAIN_RELEASE_VERSION = "sustain-release-veto-v1"


def refine_releases(
    notes: Sequence[Mapping[str, Any]],
    fret_probabilities: np.ndarray,
    release_probabilities: np.ndarray,
    *,
    release_threshold: float,
    sustain_threshold: float,
    maximum_shift_frames: int,
) -> list[dict[str, Any]]:
    """Adjust endings using peaks and duration-weighted fret evidence.

    Match control endings to same-string run maxima by maximum cardinality then
    minimum distance. Reject invalid geometry without rematching. Shortening
    requires mean fret probability below the sustain threshold; extension requires
    at least that threshold. Each frame value covers its full frame interval.
    Preserve attacks, strings, frets, order and metadata. Zero-duration notes
    remain unchanged. This experimental function is not used in production.
    """
    if (
        fret_probabilities.ndim != 3
        or fret_probabilities.shape[1:] != (6, 20)
        or not len(fret_probabilities)
        or not np.isfinite(fret_probabilities).all()
        or np.any((fret_probabilities < 0) | (fret_probabilities > 1))
        or release_probabilities.shape != fret_probabilities.shape[:2]
        or isinstance(sustain_threshold, bool)
        or not isinstance(sustain_threshold, (int, float))
        or not math.isfinite(sustain_threshold)
        or not 0 < sustain_threshold <= 1
        or isinstance(maximum_shift_frames, bool)
        or not isinstance(maximum_shift_frames, int)
        or maximum_shift_frames < 1
    ):
        raise ValueError("Invalid release refinement inputs or policy")
    peaks = select_release_pulses(
        release_probabilities, threshold=release_threshold, mode="run_max"
    )
    original = [normalize_note_coordinates(n) for n in notes]
    validate_string_intervals(original)
    if any(n["fret"] >= 20 for n in original):
        raise ValueError("Release refinement supports frets 0 through 19")
    result = [dict(n) for n in original]
    frame_start = np.arange(len(fret_probabilities)) * FRAME_DURATION
    recording_end = len(fret_probabilities) * FRAME_DURATION
    for string in range(6):
        indices = sorted(
            (i for i, n in enumerate(original) if n["string"] == string),
            key=lambda i: original[i]["time"],
        )
        next_start = {
            i: original[indices[j + 1]]["time"]
            if j + 1 < len(indices)
            else recording_end
            for j, i in enumerate(indices)
        }
        queues: dict[float, deque[int]] = defaultdict(deque)
        for i in indices:
            if original[i]["sus"] > 0:
                queues[original[i]["time"] + original[i]["sus"]].append(i)
        ends = sorted(end for end, group in queues.items() for _ in group)
        times = [float(f * FRAME_DURATION) for f in np.flatnonzero(peaks[:, string])]
        for old_end, peak in _match_sorted_onsets(
            ends, times, maximum_shift_frames * FRAME_DURATION
        ):
            i = queues[old_end].popleft()
            note = original[i]
            peak_end = round(peak, 4)
            if (
                peak_end - note["time"] < FRAME_DURATION - 0.0001
                or peak_end > next_start[i] + 1e-8
                or abs(peak_end - old_end) <= 0.0001
            ):
                continue
            duration = round(peak_end - note["time"], 4)
            new_end = note["time"] + duration
            start, end = sorted((old_end, new_end))
            if start < 0 or end > recording_end:
                continue
            weights = np.maximum(
                0,
                np.minimum(frame_start + FRAME_DURATION, end)
                - np.maximum(frame_start, start),
            )
            if weights.sum() <= 0:
                continue
            margin = float(
                np.dot(
                    weights,
                    fret_probabilities[:, string, note["fret"]].astype(np.float64)
                    - sustain_threshold,
                )
                / weights.sum()
            )
            if (new_end < old_end and margin < 0) or (
                new_end > old_end and margin >= 0
            ):
                result[i]["sus"] = duration
    validate_string_intervals(result)
    return result
