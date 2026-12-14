"""Explicit experimental release-pulse selection policies."""

from __future__ import annotations

import math
import numpy as np

RELEASE_PULSE_VERSION = "release-pulse-selection-v1"


def select_release_pulses(
    probabilities: np.ndarray, *, threshold: float, mode: str
) -> np.ndarray:
    """Select raw cells, threshold-run maxima or interior local maxima.

    Each threshold run contributes the earlier middle of its earliest maximum
    plateau. Local maxima require strictly lower observed neighbors on both
    sides; boundary plateaus are excluded. No minimum spacing, reference notes
    or inferred chart endpoints influence selection. Return a fresh binary
    (frames, 6) array. Scores remain uncalibrated correctness estimates.
    """
    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != 6
        or not len(probabilities)
        or not np.isfinite(probabilities).all()
        or np.any((probabilities < 0) | (probabilities > 1))
        or isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 < threshold <= 1
        or mode not in ("raw", "run_max", "local_max")
    ):
        raise ValueError("Invalid release probabilities or pulse policy")
    active = probabilities >= threshold
    if mode == "raw":
        return active
    selected = np.zeros_like(active)
    for string in range(6):
        values = probabilities[:, string]
        if mode == "run_max":
            edges = np.flatnonzero(np.diff(np.r_[False, active[:, string], False]))
            for start, end in zip(edges[::2], edges[1::2]):
                peak = start + int(np.argmax(values[start:end]))
                last = peak + 1
                while last < end and values[last] == values[peak]:
                    last += 1
                selected[(peak + last - 1) // 2, string] = True
        else:
            edges = np.flatnonzero(np.r_[True, values[1:] != values[:-1], True])
            for start, end in zip(edges[:-1], edges[1:]):
                if (
                    start > 0
                    and end < len(values)
                    and values[start] >= threshold
                    and values[start] > values[start - 1]
                    and values[start] > values[end]
                ):
                    selected[(start + end - 1) // 2, string] = True
    return selected
