from __future__ import annotations

import numpy as np
import pytest

from src.audio.guitar_reference_alignment import fit_reference_clock


def test_alignment_keeps_a_verified_window_and_withholds_a_shifted_one() -> None:
    """A plausible fit must not silently export events through a later timing break."""
    fit = (3.0, 12.0)
    good = (14.0, 23.0)
    shifted = (25.0, 34.0)
    rng = np.random.default_rng(20261124)
    chroma = np.zeros((800, 12))
    events = []
    for (lo, hi), change in [(fit, 0), (good, 0), (shifted, 0.35)]:
        for t, pitch in zip(
            np.arange(lo, hi, 0.25), rng.integers(0, 12, 36), strict=True
        ):
            events.append({"t": float(t), "midi": int(pitch + 60)})
            i = round((t * 1.008 + 0.8 + change + 0.04) / 0.05)
            chroma[i - 1 : i + 2, pitch] = [0.5, 1.0, 0.5]
    result = fit_reference_clock(
        chroma,
        40,
        events,
        fit_window=fit,
        verification_windows=[good, shifted],
    )
    assert result["scale"] * 20 + result["offset_sec"] == pytest.approx(
        20 * 1.008 + 0.8, abs=0.07
    )
    assert [row["accepted"] for row in result["verification"]] == [True, False]


def test_repeated_fit_cannot_establish_a_unique_recording_clock() -> None:
    """Two distinct copies of the fit phrase make the alignment ambiguous."""
    chroma = np.zeros((800, 12))
    rng = np.random.default_rng(20261125)
    events = []
    for t, pitch in zip(np.arange(3, 12, 0.25), rng.integers(0, 12, 36), strict=True):
        events.append({"t": float(t), "midi": int(pitch + 60)})
        for offset in (0, 10):
            i = round((t + offset + 0.04) / 0.05)
            chroma[i - 1 : i + 2, pitch] = [0.5, 1.0, 0.5]
    result = fit_reference_clock(
        chroma,
        40,
        events,
        fit_window=(3, 12),
        verification_windows=[(23, 32)],
    )
    assert not result["distinctive_fit"]
    assert not result["verification"][0]["accepted"]
