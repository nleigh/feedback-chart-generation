"""Continuous boundary overlap distinguishes raster labels from real intervals."""

from __future__ import annotations

import numpy as np
import pytest

from src.training.boundary_overlap import profile_boundary_overlap


def note(start, duration, string=0):
    return {"t": start, "d": duration, "string": string, "fret": 0}


class TestBoundaryOverlap:
    """Unioned continuous intervals partition selected cells without duplication."""

    def test_partial_reference_overlap_with_silent_frame(self):
        result = profile_boundary_overlap(
            [note(1, 1)], [note(0, 1.4)], np.array([False, True]), frame_duration=1
        )
        assert result["predicted_seconds"] == 1
        assert result["reference_overlap_seconds"] == pytest.approx(0.4)
        assert result["unreferenced_seconds"] == pytest.approx(0.6)

    def test_unions_strings_and_clips_recording_end(self):
        result = profile_boundary_overlap(
            [note(0, 5), note(0, 5, 1)],
            [note(0, 1), note(0, 1, 1)],
            np.ones(2, dtype=bool),
            frame_duration=1,
        )
        assert result["predicted_seconds"] == 2
        assert result["reference_overlap_seconds"] == 1

    def test_selected_cells_remain_disjoint(self):
        result = profile_boundary_overlap(
            [note(0, 3)], [note(1, 1)], np.array([True, False, True]), frame_duration=1
        )
        assert result["predicted_seconds"] == 2
        assert result["reference_overlap_seconds"] == 0

    def test_zero_duration_event_has_no_continuous_coverage(self):
        result = profile_boundary_overlap(
            [note(0, 0)], [], np.ones(1, dtype=bool), frame_duration=1
        )
        assert result["selected_frames"] == 1
        assert result["predicted_seconds"] == 0

    def test_half_open_touching_intervals(self):
        result = profile_boundary_overlap(
            [note(1, 1)], [note(0, 1)], np.ones(2, dtype=bool), frame_duration=1
        )
        assert result["reference_overlap_seconds"] == 0

    @pytest.mark.parametrize("duration", [0, float("nan"), True])
    def test_rejects_invalid_frame_duration(self, duration):
        with pytest.raises(ValueError, match="positive frame duration"):
            profile_boundary_overlap(
                [], [], np.ones(1, dtype=bool), frame_duration=duration
            )
