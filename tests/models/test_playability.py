from __future__ import annotations

from copy import deepcopy
import itertools

import pytest

from src.formatting.chart_serializer import serialize_arrangement
from src.models.playability import resolve_string_conflicts, validate_string_intervals


class TestStringIntervals:
    """Prevent physically conflicting events from reaching guitar publication."""

    def test_clipped_aliases_cannot_restore_old_sustain(self) -> None:
        notes = [
            {"t": 1.0, "d": 1.0, "string": 0, "fret": 3},
            {"t": 1.5, "d": 0.25, "string": 0, "fret": 5},
        ]
        result = resolve_string_conflicts(notes)
        assert result[0]["sus"] == 0.5
        assert all("d" not in note and "t" not in note for note in result)
        validate_string_intervals(result)

    def test_reviewed_same_string_conflict_selects_confidence(self) -> None:
        notes = [
            {"time": 66.1304, "sus": 0.0464, "string": 0, "fret": 0, "confidence": 0.4},
            {"time": 66.1304, "sus": 0.0464, "string": 0, "fret": 1, "confidence": 0.6},
            {"time": 66.1537, "sus": 0.0232, "string": 0, "fret": 3, "confidence": 0.7},
        ]
        original = deepcopy(notes)
        for order in itertools.permutations(notes):
            result = resolve_string_conflicts(order)
            assert [n["fret"] for n in result] == [1, 3]
            assert result[0]["sus"] == pytest.approx(0.0233)
            validate_string_intervals(result)
        assert notes == original

    def test_chords_on_distinct_strings_and_touching_intervals_remain(self) -> None:
        notes = [
            {"time": 1.0, "sus": 0.5, "string": 0, "fret": 3},
            {"time": 1.0, "sus": 0.5, "string": 1, "fret": 5},
            {"time": 1.5, "sus": 0.5, "string": 0, "fret": 7},
        ]
        assert resolve_string_conflicts(notes) == notes
        validate_string_intervals(notes)

    @pytest.mark.parametrize("second_time", [1.0, 1.25])
    def test_serializer_rejects_conflicts(self, second_time: float) -> None:
        notes = [
            {"time": 1.0, "sus": 0.5, "string": 0, "fret": 3},
            {"time": second_time, "sus": 0.5, "string": 0, "fret": 5},
        ]
        with pytest.raises(ValueError, match="Conflicting notes"):
            serialize_arrangement(notes)

    @pytest.mark.parametrize(
        "field,value", [("time", float("nan")), ("sus", float("inf")), ("sus", -1.0)]
    )
    def test_nonfinite_or_negative_events_are_rejected(
        self, field: str, value: float
    ) -> None:
        note = {"time": 0.0, "sus": 0.5, "string": 0, "fret": 3}
        note[field] = value
        with pytest.raises(ValueError):
            validate_string_intervals([note])
