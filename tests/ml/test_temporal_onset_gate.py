"""Temporal gating distinguishes a sharp attack from a shallow fluctuation."""

from __future__ import annotations

import numpy as np
import pytest

from src.ml.onset_segmentation import FRAME_DURATION, split_at_onsets


class TestTemporalOnsetGate:
    """A rejected boundary cannot change pitch coverage or admit a replacement."""

    @pytest.mark.parametrize("dip,expected", [(0.05, 1), (0.3, 2)])
    def test_two_sided_dip(self, dip, expected):
        onsets = np.full((24, 6), 0.95 - dip)
        onsets[12, 0] = 0.95
        notes = [{"time": 0, "sus": 24 * FRAME_DURATION, "string": 0, "fret": 3}]
        result = split_at_onsets(
            notes,
            onsets,
            threshold=0.9,
            min_segment_frames=3,
            min_temporal_prominence=0.1,
        )
        assert len(result) == expected
        assert sum(note["sus"] for note in result) == pytest.approx(notes[0]["sus"])

    def test_one_sided_rise_is_insufficient(self):
        onsets = np.zeros((24, 6))
        onsets[12, 0] = 0.95
        onsets[13:16, 0] = 0.94
        notes = [{"time": 0, "sus": 24 * FRAME_DURATION, "string": 0, "fret": 3}]
        assert (
            split_at_onsets(
                notes,
                onsets,
                threshold=0.9,
                min_segment_frames=3,
                min_temporal_prominence=0.1,
            )
            == notes
        )

    def test_no_peak_replacement(self):
        onsets = np.zeros((24, 6))
        onsets[6, 0], onsets[8, 0] = 0.93, 0.95
        onsets[9:12, 0] = 0.94
        notes = [{"time": 0, "sus": 24 * FRAME_DURATION, "string": 0, "fret": 3}]
        assert (
            split_at_onsets(
                notes,
                onsets,
                threshold=0.9,
                min_segment_frames=3,
                min_temporal_prominence=0.1,
            )
            == notes
        )

    @pytest.mark.parametrize("value", [True, -0.1, float("nan"), 1.1])
    def test_invalid_prominence(self, value):
        with pytest.raises(ValueError):
            split_at_onsets(
                [],
                np.zeros((24, 6)),
                threshold=0.9,
                min_segment_frames=3,
                min_temporal_prominence=value,
            )
