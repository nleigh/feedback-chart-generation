"""Silence diagnostics partition frames without hiding resolved activity."""

from __future__ import annotations

import numpy as np
import pytest

from src.training.silence_context import (
    compare_silent_activity,
    profile_silent_activity,
)


class TestSilenceContext:
    """Frame distance, ties, boundaries and reference silence are explicit."""

    def test_distances_and_recording_edges(self):
        reference = np.zeros(30, dtype=bool)
        reference[12] = True
        selected = ~reference
        result = profile_silent_activity(reference, selected)
        assert result["selected_frames"] == 29
        assert result["buckets"] == {
            "before_reference:1-2_frames": 2,
            "before_reference:3-10_frames": 8,
            "before_reference:over_10_frames": 2,
            "after_reference:1-2_frames": 2,
            "after_reference:3-10_frames": 8,
            "after_reference:over_10_frames": 7,
            "no_reference_activity": 0,
        }
        assert result["contiguous_runs"] == 2
        assert result["longest_run_frames"] == 17

    def test_tie_uses_preceding_frame(self):
        result = profile_silent_activity(
            np.array([True, False, True]), np.array([False, True, False])
        )
        assert result["buckets"]["after_reference:1-2_frames"] == 1

    def test_no_reference_and_empty_recording(self):
        result = profile_silent_activity(
            np.zeros(4, dtype=bool), np.ones(4, dtype=bool)
        )
        assert result["buckets"]["no_reference_activity"] == 4
        assert (
            profile_silent_activity(np.zeros(0, dtype=bool), np.zeros(0, dtype=bool))[
                "selected_frames"
            ]
            == 0
        )

    def test_partitions_added_resolved_and_shared(self):
        reference, control, candidate = [
            np.zeros((5, 6, 20), dtype=np.uint8) for _ in range(3)
        ]
        reference[0, 1, 3] = 1
        control[[0, 1, 2], 0, 0] = 1
        candidate[[0, 2, 3], 0, 1] = 1
        result = compare_silent_activity(reference, control, candidate)
        assert result["reference_silent_frames"] == 4
        assert {
            name: row["selected_frames"] for name, row in result["populations"].items()
        } == {
            "control": 2,
            "candidate": 2,
            "candidate_only": 1,
            "control_only": 1,
            "shared": 1,
        }

    def test_rejects_nonbinary_targets(self):
        reference = np.zeros((2, 6, 20))
        reference[0, 0, 0] = np.nan
        with pytest.raises(ValueError, match="binary"):
            compare_silent_activity(reference, reference, reference)

    def test_rejects_selected_reference_activity(self):
        with pytest.raises(ValueError, match="reference silence"):
            profile_silent_activity(np.ones(2, dtype=bool), np.ones(2, dtype=bool))
