"""Unison diagnostics preserve legitimate pairs and expose ambiguous support."""

from __future__ import annotations

import pytest

from src.training.unison_support import profile_unison_support


class TestUnisonSupport:
    """Local support is not a deletion rule or one-to-one event score."""

    @pytest.mark.parametrize(
        "count,category",
        [(0, "neither_supported"), (1, "one_supported"), (2, "both_supported")],
    )
    def test_partitions_reference_support(self, count, category):
        notes = [
            {"time": 1, "string": 0, "fret": 5},
            {"time": 1.05, "string": 1, "fret": 0},
        ]
        result = profile_unison_support(
            notes, notes[:count], open_midi=[40, 45, 50, 55, 59, 64], end_time=2
        )
        assert result["prediction_pairs"] == 1
        assert result["counts"][category] == 1
        assert sum(result["counts"].values()) == 1

    def test_different_tuning_changes_pair_identity(self):
        notes = [
            {"time": 1, "string": 0, "fret": 5},
            {"time": 1, "string": 1, "fret": 0},
        ]
        result = profile_unison_support(
            notes, notes, open_midi=[38, 45, 50, 55, 59, 64], end_time=2
        )
        assert result["prediction_pairs"] == 0

    def test_does_not_allocate_reference_globally(self):
        notes = [
            {"time": 1, "string": 0, "fret": 5},
            {"time": 1.01, "string": 0, "fret": 5},
            {"time": 1, "string": 1, "fret": 0},
        ]
        result = profile_unison_support(
            notes, [notes[0], notes[2]], open_midi=[40, 45, 50, 55, 59, 64], end_time=2
        )
        assert result["counts"]["both_supported"] == 2
        assert result["reference_pairs"] == 1

    def test_excludes_end_boundary_and_distant_onsets(self):
        notes = [
            {"time": 0, "string": 0, "fret": 5},
            {"time": 0.051, "string": 1, "fret": 0},
            {"time": 1, "string": 0, "fret": 5},
            {"time": 1, "string": 1, "fret": 0},
        ]
        result = profile_unison_support(
            notes, notes, open_midi=[40, 45, 50, 55, 59, 64], end_time=1
        )
        assert result["prediction_pairs"] == 0
