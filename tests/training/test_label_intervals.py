"""Regression coverage for canonical duration, window and exclusion semantics."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.models.chart import CanonicalNote
from src.training.label_generator import LABEL_CONTRACT_VERSION, create_binary_targets


class TestLabelIntervals:
    """Keep note intervals faithful across supported producer representations."""

    @pytest.mark.parametrize("time_key", ["t", "time"])
    @pytest.mark.parametrize("duration_key", ["d", "sus", "sustain"])
    def test_aliases_preserve_full_duration(self, time_key, duration_key) -> None:
        note = {time_key: 0.1, duration_key: 1.0, "string": 2, "fret": 7}
        labels = create_binary_targets([note], 100)
        assert np.flatnonzero(labels[:, 2, 7]).tolist() == list(range(5, 55))

    @pytest.mark.parametrize(
        "start,duration,active",
        [
            (-0.5, 0.1, []),
            (-0.2, 0.2, []),
            (-0.2, 0.4, [0, 1]),
            (0.3, 0.5, [3, 4]),
            (0.5, 0.1, []),
            (1.0, 0.5, []),
            (0.0, 0.0, [0]),
            (0.5, 0.0, []),
            (0.499, 0.0, [4]),
        ],
    )
    def test_half_open_window_intersection(self, start, duration, active) -> None:
        labels = create_binary_targets(
            [{"t": start, "d": duration, "string": 0, "fret": 1}], 5, 0.1
        )
        assert np.flatnonzero(labels[:, 0, 1]).tolist() == active

    def test_absolute_window_offsets_and_canonical_objects(self) -> None:
        labels = create_binary_targets(
            [CanonicalNote(t=10.1, d=0.2, string=0, fret=3)],
            5,
            0.1,
            window_start_seconds=10,
        )
        assert np.flatnonzero(labels[:, 0, 3]).tolist() == [1, 2]

    @pytest.mark.parametrize(
        "change",
        [
            {"t": float("nan")},
            {"d": float("inf")},
            {"d": -1},
            {"string": 0.5},
            {"string": True},
            {"fret": -1},
            {"fret": 25},
        ],
    )
    def test_invalid_notes_are_counted_without_fabricating_targets(
        self, change
    ) -> None:
        report = {}
        labels = create_binary_targets(
            [{"t": 0, "d": 0.1, "string": 0, "fret": 1, **change}], 5, report=report
        )
        assert not labels.any()
        assert report["exclusions"]["invalid_note"] == 1
        assert report["excluded_notes"] == 1

    def test_coverage_counts_every_exclusion_and_preserves_input(self) -> None:
        notes = [
            {"time": -0.1, "sus": 0.2, "string": 0, "fret": 1},
            {"time": 0, "sus": 0.1, "string": 0, "fret": 24},
            {"time": 10, "sus": 1, "string": 0, "fret": 1},
            {"time": 0, "string": 0},
        ]
        original = json.dumps(notes)
        report = {}
        create_binary_targets(notes, 5, 0.1, report=report)
        assert report["contract_version"] == LABEL_CONTRACT_VERSION
        assert report["input_notes"] == 4
        assert report["labeled_notes"] == report["clipped_notes"] == 1
        assert report["excluded_notes"] == 3
        assert report["exclusions"] == {
            "invalid_note": 1,
            "unsupported_fret": 1,
            "outside_window": 1,
        }
        assert json.dumps(notes) == original
        extended = create_binary_targets([notes[1]], 5, 0.1, num_frets=25)
        assert extended[0, 0, 24] == 1

    @pytest.mark.parametrize("hop", [float("nan"), float("inf"), -0.1])
    def test_invalid_frame_duration_is_rejected(self, hop) -> None:
        with pytest.raises(ValueError, match="hop_length_seconds"):
            create_binary_targets([], 5, hop)

    def test_postprocessor_duration_survives_canonical_round_trip(self) -> None:
        from src.ml.crnn_postprocessor import (
            FRAME_DURATION,
            _extract_notes_at_threshold,
        )

        probabilities = np.zeros((12, 6, 20))
        probabilities[2:9, 0, 4] = 0.9
        events = _extract_notes_at_threshold(probabilities, 0.5)
        canonical = [CanonicalNote.model_validate(event) for event in events]
        labels = create_binary_targets(canonical, 12, FRAME_DURATION)
        assert np.flatnonzero(labels[:, 0, 4]).tolist() == list(range(2, 9))

    def test_serializer_round_trip_preserves_high_fret_sustain(self) -> None:
        from src.formatting.chart_serializer import serialize_arrangement

        notes = [CanonicalNote(t=0.1, d=0.2, string=1, fret=24)]
        restored = json.loads(serialize_arrangement([n.model_dump() for n in notes]))[
            "notes"
        ]
        before = create_binary_targets(notes, 10, 0.1, num_frets=25)
        after = create_binary_targets(restored, 10, 0.1, num_frets=25)
        np.testing.assert_array_equal(before, after)
        assert np.flatnonzero(after[:, 1, 24]).tolist() == [1, 2]
