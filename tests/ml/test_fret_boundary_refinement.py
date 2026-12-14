"""Confidence-only end refinement preserves attacks and minimum note extent."""

from __future__ import annotations

import numpy as np
import pytest

from src.ml.crnn_postprocessor import FRAME_DURATION
from src.ml.fret_boundary_refinement import trim_low_confidence_ends


class TestEndRefinement:
    """Only contiguous weak tail frames may be shortened."""

    def test_trims_tail_without_mutation_or_attack_change(self):
        notes = [
            {
                "time": 0,
                "sus": 4 * FRAME_DURATION,
                "string": 0,
                "fret": 3,
                "confidence": 0.8,
            }
        ]
        frets = np.ones((4, 6, 20))
        frets[2:, 0, 3] = 0.55
        result = trim_low_confidence_ends(notes, frets, threshold=0.7, max_frames=2)
        assert result[0] == {**notes[0], "sus": round(2 * FRAME_DURATION, 4)}
        assert notes[0]["sus"] == 4 * FRAME_DURATION

    def test_stops_at_strong_tail_frame(self):
        frets = np.full((4, 6, 20), 0.1)
        frets[2, 0, 0] = 0.9
        notes = [{"t": 0, "d": 4 * FRAME_DURATION, "string": 0, "fret": 0}]
        assert trim_low_confidence_ends(notes, frets, threshold=0.7, max_frames=3)[0][
            "d"
        ] == round(3 * FRAME_DURATION, 4)

    def test_keeps_one_frame_and_updates_all_duration_aliases(self):
        notes = [
            {
                "t": 0,
                "d": 2 * FRAME_DURATION,
                "sus": 2 * FRAME_DURATION,
                "string": 0,
                "fret": 0,
            }
        ]
        result = trim_low_confidence_ends(
            notes, np.zeros((2, 6, 20)), threshold=0.7, max_frames=2
        )[0]
        assert result["d"] == result["sus"] == round(FRAME_DURATION, 4)

    def test_disabled_is_exact(self):
        notes = [{"time": 0, "sus": 0.0232, "string": 0, "fret": 0}]
        assert (
            trim_low_confidence_ends(
                notes, np.zeros((2, 6, 20)), threshold=0.7, max_frames=0
            )
            == notes
        )

    def test_rejects_nonfinite_probabilities(self):
        with pytest.raises(ValueError, match="valid probabilities"):
            trim_low_confidence_ends(
                [], np.full((1, 6, 20), np.nan), threshold=0.7, max_frames=1
            )
