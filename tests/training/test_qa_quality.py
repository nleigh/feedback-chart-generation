"""QA edits must improve reference metrics rather than merely change a chart."""

from __future__ import annotations

import pytest

from src.training.qa_quality import compare_qa_quality, window_notes


class TestQAQuality:
    """Measure improvements, no-ops and regressions against the same reference."""

    def test_fix_is_measured_as_improvement(self):
        reference = [{"t": 1, "d": 0.5, "string": 0, "fret": 5}]
        before = [{"time": 1, "sus": 0.5, "string": 0, "fret": 6}]
        result = compare_qa_quality(before, reference, reference, 3)
        assert result["improved_without_measured_regression"]
        assert result["delta"]["frame_string_fret_f1"] > 0.99
        assert result["delta"]["event_onset_f1"] == 1
        assert result["added_events"] == result["removed_events"] == 1

    def test_unchanged_aliases_are_not_improvement(self):
        note = [{"t": 1, "d": 0.5, "string": 0, "fret": 5}]
        alias = [{"time": 1, "sustain": 0.5, "string": 0, "fret": 5}]
        result = compare_qa_quality(note, alias, note, 3)
        assert not result["improved_without_measured_regression"]
        assert result["added_events"] == result["removed_events"] == 0

    def test_false_addition_is_regression(self):
        note = [{"t": 1, "d": 0.5, "string": 0, "fret": 5}]
        added = [{"t": 2, "d": 0.5, "string": 1, "fret": 5}]
        result = compare_qa_quality(note, note + added, note, 3)
        assert not result["improved_without_measured_regression"]
        assert result["delta"]["event_false_additions_count"] == 1
        assert result["delta"]["event_onset_f1"] < 0

    def test_window_clips_intervals_and_points(self):
        notes = [
            {"t": 8, "d": 5, "string": 0, "fret": 5},
            {"t": 12, "d": 0, "string": 1, "fret": 6},
        ]
        assert window_notes(notes, 10, 2) == [
            {"time": 0, "sus": 2, "string": 0, "fret": 5}
        ]

    @pytest.mark.parametrize(
        "start,duration", [(-1, 2), (0, 0), (float("nan"), 2), (0, float("inf"))]
    )
    def test_invalid_window_is_rejected(self, start, duration):
        with pytest.raises(ValueError, match="Window"):
            window_notes([], start, duration)

    def test_unsupported_reference_frets_remain_visible(self):
        result = compare_qa_quality(
            [], [], [{"t": 1, "d": 0.5, "string": 0, "fret": 24}], 3
        )
        assert result["reference_label_report"]["exclusions"]["unsupported_fret"] == 1
        assert not result["improved_without_measured_regression"]


class TestSourceWindowQuality:
    """Clipped sustained context must not become an observed onset."""

    def test_carry_in_is_frame_context_only(self):
        from src.training.qa_quality import compare_qa_window_quality

        source = [{"t": 8, "d": 4, "string": 0, "fret": 5}]
        local = window_notes(source, 10, 2)
        result = compare_qa_window_quality(source, local, source, 10, 2)
        assert result["before"]["frame_metrics"]["string_fret_f1"] > 0.99
        assert result["before"]["event_metrics"]["predicted_events"] == 0
        assert result["before"]["event_metrics"]["reference_events"] == 0
        assert result["window_onset_evidence"]["ambiguous_after_boundary_events"] == 1
        assert not result["improved_without_measured_regression"]

    def test_true_boundary_events_and_duplicates_survive(self):
        from src.training.qa_quality import compare_qa_window_quality

        notes = [{"t": t, "d": 0, "string": 0, "fret": 5} for t in (10, 10, 11, 12)]
        result = compare_qa_window_quality([], window_notes(notes, 10, 2), notes, 10, 2)
        assert result["after"]["event_metrics"]["reference_events"] == 3
        assert (
            result["after"]["event_metrics"]["scores_by_tolerance_ms"]["50"][
                "true_positives"
            ]
            == 3
        )
        assert result["window_onset_evidence"]["ambiguous_after_boundary_events"] == 0
        assert result["improved_without_measured_regression"]

    def test_ambiguous_boundary_cannot_claim_other_improvement(self):
        from src.training.qa_quality import compare_qa_window_quality

        carry = {"t": 8, "d": 4, "string": 0, "fret": 5}
        actual = {"t": 11, "d": 0.5, "string": 1, "fret": 7}
        result = compare_qa_window_quality(
            [carry], window_notes([carry, actual], 10, 2), [carry, actual], 10, 2
        )
        assert result["delta"]["frame_string_fret_f1"] > 0
        assert result["window_onset_evidence"]["after_onset_scores_provisional"]
        assert not result["improved_without_measured_regression"]

    def test_note_ending_at_start_is_not_carry_in(self):
        from src.training.qa_quality import compare_qa_window_quality

        old = {"t": 8, "d": 2, "string": 0, "fret": 5}
        new = {"t": 10, "d": 1, "string": 0, "fret": 5}
        result = compare_qa_window_quality(
            [old], window_notes([new], 10, 2), [old, new], 10, 2
        )
        assert result["window_onset_evidence"]["reference_carry_in_notes"] == 0
        assert result["improved_without_measured_regression"]

    def test_overflowing_window_is_rejected(self):
        with pytest.raises(ValueError, match="Window"):
            window_notes([], 1e308, 1e308)
