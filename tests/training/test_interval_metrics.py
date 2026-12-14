"""Continuous coverage handles duplicates, pitch identity and clipped sustains."""

from __future__ import annotations

import pytest

from src.training.interval_metrics import evaluate_interval_coverage


def note(start=0.0, duration=1.0, string=0, fret=3):
    """Return one canonical test interval."""
    return {"t": start, "d": duration, "string": string, "fret": fret}


class TestIntervalCoverage:
    """Occupancy evidence must not inflate with duplicates or wrong frets."""

    def test_union_does_not_double_count_predictions(self):
        result = evaluate_interval_coverage(
            [note(0, 0.75), note(0.5, 0.5), note(0, 0.75)],
            [note()],
            end_time=2,
        )
        assert result["correct_string_fret_seconds"] == 1
        assert result["predicted_string_fret_seconds"] == 1
        assert result["false_string_fret_seconds"] == 0

    def test_same_pitch_on_different_string_does_not_match(self):
        result = evaluate_interval_coverage(
            [note(string=1), note(fret=4)], [note()], end_time=2
        )
        assert result["correct_string_fret_seconds"] == 0
        assert result["false_string_fret_seconds"] == 2
        assert result["missed_string_fret_seconds"] == 1

    def test_tail_clipping_and_exclusion(self):
        result = evaluate_interval_coverage(
            [note(0.75, 1), note(1, 1)], [note(0.5, 2)], end_time=1
        )
        assert result["correct_string_fret_seconds"] == 0.25
        assert result["missed_string_fret_seconds"] == 0.25
        assert result["excluded_prediction_events"] == 1
        bucket = result["reference_duration_buckets"]["at_least_1s"]
        assert bucket["reference_event_seconds"] == 0.5
        assert bucket["covered_reference_event_seconds"] == 0.25

    def test_reference_bucket_counts_are_event_weighted(self):
        result = evaluate_interval_coverage([note()], [note(), note()], end_time=2)
        assert result["reference_string_fret_seconds"] == 1
        bucket = result["reference_duration_buckets"]["at_least_1s"]
        assert bucket["reference_events"] == 2
        assert bucket["covered_reference_event_seconds"] == 2

    def test_exact_bucket_boundaries_and_zero_duration(self):
        result = evaluate_interval_coverage(
            [], [note(duration=d) for d in (0, 0.05, 0.25, 1)], end_time=2
        )
        buckets = result["reference_duration_buckets"]
        assert [b["reference_events"] for b in buckets.values()] == [1, 1, 1, 1]
        assert buckets["under_50ms"]["reference_event_seconds"] == 0
        assert result["correct_string_fret_seconds"] == 0

    @pytest.mark.parametrize("end", [True, 0, -1, float("inf"), float("nan")])
    def test_invalid_window(self, end):
        with pytest.raises(ValueError):
            evaluate_interval_coverage([], [], end_time=end)

    def test_empty_population(self):
        result = evaluate_interval_coverage([], [], end_time=1)
        assert result["predicted_string_fret_seconds"] == 0
        assert result["reference_string_fret_seconds"] == 0
