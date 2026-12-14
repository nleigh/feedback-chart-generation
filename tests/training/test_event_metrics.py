"""Event counts retain information that occupancy grids cannot represent."""

from __future__ import annotations

import pytest

from src.training.event_metrics import evaluate_note_events, score_note_event_onsets
from src.training.qa_quality import compare_qa_quality


def note(time: float, fret: int = 5, string: int = 0) -> dict:
    """Create a short chart event for measurement fixtures."""
    return {"t": time, "d": 0.5, "string": string, "fret": fret}


class TestEventMetrics:
    """Score original events with exact tolerance and one-to-one matching."""

    @pytest.mark.parametrize("milliseconds", [25, 50, 100])
    def test_single_tolerance_api_preserves_existing_report(self, milliseconds):
        predictions = [note(0.04), note(0.09), note(0.09, 24)]
        references = [note(0), note(0.05), note(0.1, 24)]
        assert (
            score_note_event_onsets(
                predictions, references, tolerance_seconds=milliseconds / 1000
            )
            == evaluate_note_events(predictions, references)["scores_by_tolerance_ms"][
                str(milliseconds)
            ]
        )

    def test_onset_only_still_validates_coordinates(self):
        with pytest.raises(ValueError):
            score_note_event_onsets(
                [note(1, 25)], [], tolerance_seconds=0.02, match_string_fret=False
            )

    def test_touching_notes_are_not_one_sustain(self):
        reference = [note(0), note(0.5)]
        merged = [{**note(0), "d": 1}]
        result = compare_qa_quality(reference, merged, reference, 2)
        assert result["delta"]["frame_string_fret_f1"] == 0
        assert result["delta"]["event_onset_f1"] == pytest.approx(-1 / 3)
        assert not result["improved_without_measured_regression"]

    def test_duplicates_are_separate_false_additions(self):
        score = evaluate_note_events([note(1), note(1)], [note(1)])
        assert score["predicted_events"] == 2
        assert score["scores_by_tolerance_ms"]["50"]["false_additions_count"] == 1

    def test_subframe_rearticulations_survive(self):
        notes = [note(1), note(1.001)]
        score = evaluate_note_events(notes, notes)
        assert score["scores_by_tolerance_ms"]["25"]["true_positives"] == 2

    @pytest.mark.parametrize("milliseconds", [25, 50, 100])
    def test_exact_tolerance_boundary(self, milliseconds):
        inside = evaluate_note_events([note(1 + milliseconds / 1000)], [note(1)])
        outside = evaluate_note_events(
            [note(1 + milliseconds / 1000 + 1e-7)], [note(1)]
        )
        assert (
            inside["scores_by_tolerance_ms"][str(milliseconds)]["true_positives"] == 1
        )
        assert (
            outside["scores_by_tolerance_ms"][str(milliseconds)]["true_positives"] == 0
        )

    def test_maximum_matching_and_order_invariance(self):
        predictions = [note(0.04), note(0.09)]
        references = [note(0), note(0.05)]
        score = evaluate_note_events(predictions, references)
        assert score["scores_by_tolerance_ms"]["50"]["true_positives"] == 2
        assert evaluate_note_events(predictions[::-1], references[::-1]) == score

    def test_string_and_fret_must_match(self):
        score = evaluate_note_events([note(1, 6), note(1, 5, 1)], [note(1)])
        assert score["scores_by_tolerance_ms"]["100"]["true_positives"] == 0

    def test_high_frets_count_as_missed_references(self):
        score = evaluate_note_events([], [note(1, 24)])
        assert score["reference_events"] == 1
        assert score["scores_by_tolerance_ms"]["50"]["missed_reference_rate"] == 1

    def test_empty_populations_are_not_perfect(self):
        score = evaluate_note_events([], [])
        assert score["scores_by_tolerance_ms"]["50"]["f1"] == 0

    def test_half_open_onset_window(self):
        score = evaluate_note_events([note(1), note(2)], [note(1), note(3)], end_time=2)
        assert score["predicted_events"] == score["reference_events"] == 1
        assert score["excluded_outside_window_predictions"] == 1
        assert score["excluded_outside_window_references"] == 1

    @pytest.mark.parametrize(
        "bad", [{"t": -1}, {"fret": 25}, {"string": True}, {"d": float("nan")}]
    )
    def test_invalid_notes_fail_closed(self, bad):
        with pytest.raises(ValueError):
            evaluate_note_events([{**note(1), **bad}], [])
