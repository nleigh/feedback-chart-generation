"""Onset splitting preserves occupied intervals and separates distinct peaks."""

from __future__ import annotations

import numpy as np
import pytest

from src.ml.onset_segmentation import FRAME_DURATION, split_at_onsets
from src.training.label_generator import create_binary_targets


def retained_note(frames=24):
    """Return a retained interval with metadata that must survive segmentation."""
    return {
        "time": 0.0,
        "sus": frames * FRAME_DURATION,
        "string": 0,
        "fret": 3,
        "confidence": 0.7,
    }


class TestOnsetSegmentation:
    """The decoder never adds occupied frames or splits on another string."""

    def test_multiple_attacks_preserve_coverage_and_metadata(self):
        onsets = np.zeros((30, 6))
        onsets[[6, 12, 18], 0] = 0.9
        original = retained_note()
        result = split_at_onsets(
            [original], onsets, threshold=0.5, min_segment_frames=3
        )
        assert len(result) == 4
        assert sum(note["sus"] for note in result) == pytest.approx(original["sus"])
        assert all(note["fret"] == 3 and note["confidence"] == 0.7 for note in result)
        assert np.array_equal(
            create_binary_targets([original], 30, FRAME_DURATION),
            create_binary_targets(result, 30, FRAME_DURATION),
        )
        assert original == retained_note()

    def test_plateau_produces_one_middle_peak(self):
        onsets = np.zeros((30, 6))
        onsets[5:9, 0] = 0.9
        result = split_at_onsets(
            [retained_note()], onsets, threshold=0.5, min_segment_frames=3
        )
        assert len(result) == 2
        assert result[1]["time"] == round(6 * FRAME_DURATION, 4)

    def test_stronger_close_peak_wins(self):
        onsets = np.zeros((30, 6))
        onsets[6, 0], onsets[8, 0] = 0.8, 0.9
        result = split_at_onsets(
            [retained_note()], onsets, threshold=0.5, min_segment_frames=3
        )
        assert len(result) == 2
        assert result[1]["time"] == round(8 * FRAME_DURATION, 4)

    def test_endpoints_and_wrong_string_do_not_split(self):
        onsets = np.zeros((30, 6))
        onsets[[1, 23], 0] = 1
        onsets[12, 1] = 1
        assert split_at_onsets(
            [retained_note()], onsets, threshold=0.5, min_segment_frames=3
        ) == [retained_note()]

    def test_aliases_are_normalized(self):
        onsets = np.zeros((30, 6))
        onsets[12, 0] = 1
        result = split_at_onsets(
            [{"t": 0, "d": 24 * FRAME_DURATION, "s": 0, "f": 3}],
            onsets,
            threshold=0.5,
            min_segment_frames=3,
        )
        assert len(result) == 2
        assert all("t" not in note and "d" not in note for note in result)

    @pytest.mark.parametrize(
        "threshold,minimum",
        [(0, 3), (float("nan"), 3), (True, 3), (0.5, True), (0.5, 0), (0.5, 1.5)],
    )
    def test_invalid_policy(self, threshold, minimum):
        with pytest.raises(ValueError):
            split_at_onsets(
                [], np.zeros((30, 6)), threshold=threshold, min_segment_frames=minimum
            )

    def test_conflicting_input_intervals_rejected(self):
        with pytest.raises(ValueError, match="Conflicting notes"):
            split_at_onsets(
                [retained_note(), retained_note()],
                np.zeros((30, 6)),
                threshold=0.5,
                min_segment_frames=3,
            )
