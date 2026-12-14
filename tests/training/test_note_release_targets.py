"""Release-target boundaries, adjacent notes and exclusion accounting."""

from __future__ import annotations

import numpy as np
import pytest
from src.training.note_release_targets import create_note_release_targets


class TestNoteReleaseTargets:
    def test_adjacent_same_fret_notes_retain_releases(self):
        notes = [
            {"t": 0, "d": 0.25, "string": 0, "fret": 5},
            {"t": 0.25, "d": 0.25, "string": 0, "fret": 5},
        ]
        assert np.argwhere(create_note_release_targets(notes, 8, 0.125)).tolist() == [
            [2, 0],
            [4, 0],
        ]

    def test_no_artificial_window_release(self):
        full = create_note_release_targets(
            [{"t": 0, "d": 0.75, "string": 0, "fret": 5}], 8, 0.125
        )
        assert not full[:4].any()
        assert np.argwhere(full[4:]).tolist() == [[2, 0]]

    def test_tail_rounding_and_censored_releases_are_not_clamped(self):
        report = {}
        notes = [
            {"t": 0, "d": d, "string": 0, "fret": 5} for d in [0.875, 0.9375, 1, 1.1, 0]
        ]
        target = create_note_release_targets(notes, 8, 0.125, report=report)
        assert np.argwhere(target).tolist() == [[7, 0]]
        assert report["exclusions"]["rounded_outside_recording"] == 1
        assert report["exclusions"]["right_censored"] == 2
        assert report["exclusions"]["zero_duration"] == 1
        assert report["admitted_events"] + report["excluded_events"] == 5

    def test_aliases_collisions_and_invalid_events(self):
        notes = [
            {"time": 0, "sustain": 0.0625, "string": 1, "fret": 5},
            {"t": 0, "d": 0.0625, "string": 1, "fret": 7},
            {"t": 0, "d": 0.2, "string": 1, "fret": 24},
            {"t": float("nan"), "d": 0.2, "string": 0, "fret": 0},
        ]
        report = {"old": True}
        targets = create_note_release_targets(notes, 8, 0.125, report=report)
        assert np.argwhere(targets).tolist() == [[1, 1]]
        assert report["same_frame_collisions"] == 1
        assert report["excluded_events"] == 2
        assert "old" not in report

    @pytest.mark.parametrize(
        "frames,hop",
        [(0, 0.1), (True, 0.1), (1.5, 0.1), (8, 0), (8, float("nan")), (8, True)],
    )
    def test_invalid_grid(self, frames, hop):
        with pytest.raises(ValueError):
            create_note_release_targets([], frames, hop)
