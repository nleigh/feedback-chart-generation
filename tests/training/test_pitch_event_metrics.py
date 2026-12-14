"""Pitch matching keeps duplicate events and distinguishes octave errors."""

from __future__ import annotations

import pytest

from src.models.chart import STANDARD_E_TUNING
from src.training.pitch_event_metrics import compare_event_identity


def note(string=0, fret=5, time=1.0):
    """Return a canonical fixture event."""
    return {"t": time, "d": 0.1, "string": string, "fret": fret}


def compare(predictions, references, tuning=STANDARD_E_TUNING):
    """Compare fixtures within a two-second recording."""
    return compare_event_identity(predictions, references, open_midi=tuning, end_time=2)


class TestPitchEventMetrics:
    """Relaxed identities never let multiple predictions consume one reference."""

    def test_alternative_fingering_only_pitch_matches(self):
        result = compare([note()], [note(string=1, fret=0)])
        assert result["scores"]["string_fret"]["50"]["true_positives"] == 0
        assert result["scores"]["midi_pitch"]["50"]["true_positives"] == 1

    def test_duplicate_unison_still_counts_false_addition(self):
        result = compare([note(), note(string=1, fret=0)], [note()])
        assert result["scores"]["midi_pitch"]["50"]["true_positives"] == 1
        assert result["scores"]["midi_pitch"]["50"]["false_additions_count"] == 1
        assert result["cross_string_same_pitch_pairs_within_50ms"]["predictions"] == 1

    def test_reference_unisons_remain_separate(self):
        result = compare([note()], [note(), note(string=1, fret=0)])
        assert result["scores"]["midi_pitch"]["50"]["missed_reference_count"] == 1

    def test_octave_error_is_not_pitch_match(self):
        result = compare([note()], [note(string=2, fret=7)])
        assert result["scores"]["midi_pitch"]["50"]["true_positives"] == 0
        assert result["scores"]["onset_only"]["50"]["true_positives"] == 1

    def test_explicit_tuning_changes_pitch_identity(self):
        result = compare(
            [note(fret=7)], [note(string=1, fret=0)], [38, 45, 50, 55, 59, 64]
        )
        assert result["scores"]["midi_pitch"]["50"]["true_positives"] == 1

    def test_tolerance_and_recording_end(self):
        result = compare([note(time=1.05), note(time=2)], [note()])
        assert result["excluded_predictions"] == 1
        assert result["scores"]["midi_pitch"]["25"]["true_positives"] == 0
        assert result["scores"]["midi_pitch"]["50"]["true_positives"] == 1

    @pytest.mark.parametrize("tuning", [[40] * 5, [True] * 6, [128] * 6])
    def test_invalid_tuning(self, tuning):
        with pytest.raises(ValueError):
            compare([], [], tuning)
