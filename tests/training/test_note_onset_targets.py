"""Regression evidence for event-derived onset supervision."""

from __future__ import annotations

import numpy as np
import pytest

from src.training.note_onset_targets import create_note_onset_targets


class TestNoteOnsetTargets:
    """Verify event, quantization, collision and window semantics."""

    def test_repeated_notes_legato_and_collisions(self) -> None:
        notes = [
            {"t": 0, "d": 0.25, "string": 0, "fret": 5},
            {"t": 0.25, "d": 0.25, "string": 0, "fret": 5},
            {"t": 0.5, "d": 0.25, "string": 0, "fret": 7, "techniques": ["hammer_on"]},
            {"t": 0.51, "string": 0, "fret": 9},
            {"t": 0.5, "string": 1, "fret": 7},
        ]
        report = {}
        targets = create_note_onset_targets(notes, 8, 0.125, report=report)
        assert np.argwhere(targets).tolist() == [[0, 0], [2, 0], [4, 0], [4, 1]]
        assert report["admitted_events"] == 5
        assert report["same_frame_collisions"] == 1
        assert report["positive_cells"] == 4

    def test_window_slice_does_not_invent_starts(self) -> None:
        notes = [
            {"t": 0, "d": 1, "string": 0, "fret": 5},
            {"t": 0.5, "d": 0.25, "string": 1, "fret": 7},
        ]
        full = create_note_onset_targets(notes, 8, 0.125)
        assert not full[4:, 0].any()
        assert np.argwhere(full[4:]).tolist() == [[0, 1]]

    def test_boundaries_and_tail(self) -> None:
        report = {}
        notes = [
            {"t": t, "d": 0.5, "string": 0, "fret": 0}
            for t in [-0.1, 0, 0.0625, 0.999, 1]
        ]
        targets = create_note_onset_targets(notes, 8, 0.125, report=report)
        assert np.flatnonzero(targets[:, 0]).tolist() == [0, 1, 7]
        assert report["exclusions"]["outside_recording"] == 2
        assert report["tail_clamped_events"] == 1

    @pytest.mark.parametrize(
        "change",
        [
            {"t": True},
            {"t": float("nan")},
            {"d": -1},
            {"string": 6},
            {"string": 0.5},
            {"fret": -1},
            {"t": 0, "time": 1},
        ],
    )
    def test_invalid_coordinates(self, change: dict) -> None:
        report = {}
        targets = create_note_onset_targets(
            [{"t": 0, "string": 0, "fret": 0, **change}], 5, 0.1, report=report
        )
        assert not targets.any()
        assert report["exclusions"]["invalid_note"] == 1

    def test_aliases_and_unsupported_frets(self) -> None:
        report = {}
        notes = [
            {"time_seconds": "0.1", "duration_seconds": "0", "s": "2", "f": "19"},
            {"t": 0, "string": 0, "fret": 20},
        ]
        targets = create_note_onset_targets(notes, 5, 0.1, report=report)
        assert np.argwhere(targets).tolist() == [[1, 2]]
        assert report["exclusions"]["unsupported_fret"] == 1
        assert (
            report["input_events"]
            == report["admitted_events"] + report["excluded_events"]
        )

    @pytest.mark.parametrize(
        "frames,hop", [(0, 0.1), (True, 0.1), (5, True), (5, 0), (5, float("inf"))]
    )
    def test_invalid_grid(self, frames: int, hop: float) -> None:
        with pytest.raises(ValueError):
            create_note_onset_targets([], frames, hop)
