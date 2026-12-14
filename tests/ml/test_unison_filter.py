"""A unison filter must abstain when confidence or interval evidence is weak."""

from __future__ import annotations

import pytest

from src.ml.unison_filter import filter_unisons


class TestUnisonFilter:
    """Only retained stronger notes can suppress weak complete competitors."""

    @pytest.fixture
    def notes(self):
        return [
            {"time": 1, "sus": 1, "string": 0, "fret": 5, "confidence": 0.95},
            {"time": 1.01, "sus": 0.8, "string": 1, "fret": 0, "confidence": 0.6},
        ]

    def apply(self, notes):
        return filter_unisons(
            notes, open_midi=[40, 45, 50, 55, 59, 64], margin=0.2, weak_ceiling=0.8
        )

    def test_removes_weak_contained_competitor_without_mutation(self, notes):
        result = self.apply(notes)
        assert result == notes[:1]
        assert len(notes) == 2
        assert result[0] is not notes[0]

    @pytest.mark.parametrize(
        "patch",
        [
            {"confidence": 0.85},
            {"confidence": 0.95},
            {"confidence": None},
            {"sus": 2},
            {"time": 1.06},
            {"fret": 1},
            {"sus": 0},
        ],
    )
    def test_abstains(self, notes, patch):
        notes[1].update(patch)
        assert self.apply(notes) == notes

    def test_preserves_order(self, notes):
        notes.reverse()
        assert self.apply(notes) == notes[1:]

    @pytest.mark.parametrize("confidence", [True, float("nan"), -0.1, 1.1])
    def test_rejects_invalid_confidence(self, notes, confidence):
        notes[1]["confidence"] = confidence
        with pytest.raises(ValueError):
            self.apply(notes)
