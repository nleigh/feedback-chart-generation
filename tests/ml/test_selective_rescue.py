"""Selective rescue changes only which previously added segments survive."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from src.ml.crnn_postprocessor import FRAME_DURATION
from src.ml.selective_rescue import select_rescued_notes


def _note(frame: int, string: int = 0, fret: int = 3) -> dict:
    return {
        "time": frame * FRAME_DURATION,
        "sus": 2 * FRAME_DURATION,
        "string": string,
        "fret": fret,
        "confidence": 0.01,
    }


class TestSelectiveRescue:
    """Original identity, sampling, thresholds and interval safety are explicit."""

    def test_originals_survive_low_scores_and_metadata_is_unchanged(self):
        original = [{**_note(0), "techniques": ["hammer_on"]}]
        added = _note(4)
        expanded = original + [added]
        saved = deepcopy(expanded)
        frets = np.zeros((10, 6, 20))
        frets[4:7, 0, 3] = [0.98, 0.99, 1.0]
        result = select_rescued_notes(original, expanded, frets, threshold=0.975)
        assert result == expanded
        assert expanded == saved
        assert result[0] is not original[0]
        assert result[1]["confidence"] == 0.01

    def test_inherited_confidence_cannot_keep_weak_addition(self):
        added = {**_note(3), "confidence": 1.0}
        frets = np.full((8, 6, 20), 0.8)
        assert select_rescued_notes([], [added], frets, threshold=0.9) == []

    def test_exact_threshold_is_inclusive(self):
        note = _note(2)
        frets = np.full((8, 6, 20), 0.9375)
        assert select_rescued_notes([], [note], frets, threshold=0.9375) == [note]
        assert (
            select_rescued_notes([], [note], frets, threshold=np.nextafter(0.9375, 1.0))
            == []
        )

    def test_future_mean_not_single_peak_and_tail_clipping(self):
        first, last = _note(1), _note(7)
        last["sus"] = FRAME_DURATION
        frets = np.zeros((8, 6, 20))
        frets[1:4, 0, 3] = [1.0, 0.5, 0.5]
        frets[7, 0, 3] = 0.95
        assert select_rescued_notes([], [first, last], frets, threshold=0.9) == [last]

    @pytest.mark.parametrize("change", ["omit", "confidence", "time", "fret"])
    def test_changed_original_is_rejected(self, change):
        original = [_note(1)]
        expanded = deepcopy(original)
        if change == "omit":
            expanded.clear()
        else:
            expanded[0][change] += 0.1 if change != "fret" else 1
        with pytest.raises(ValueError, match="changed or omitted"):
            select_rescued_notes(
                original, expanded, np.ones((20, 6, 20)), threshold=0.9
            )

    def test_simultaneous_different_strings_are_preserved(self):
        notes = [_note(2, 0, 7), _note(2, 1, 2)]
        result = select_rescued_notes([], notes, np.ones((8, 6, 20)), threshold=1)
        assert result == notes

    @pytest.mark.parametrize("threshold", [True, 0, 1.1, float("nan")])
    def test_invalid_threshold(self, threshold):
        with pytest.raises(ValueError, match="threshold"):
            select_rescued_notes([], [], np.ones((8, 6, 20)), threshold=threshold)

    def test_invalid_capture_and_overlapping_notes_are_rejected(self):
        frets = np.ones((8, 6, 20))
        frets[0, 0, 0] = np.nan
        with pytest.raises(ValueError, match="probabilities"):
            select_rescued_notes([], [], frets, threshold=0.9)
        with pytest.raises(ValueError):
            select_rescued_notes(
                [], [_note(1), _note(2)], np.ones((8, 6, 20)), threshold=0.9
            )
