"""Event matching and false-removal accounting for detector experiments."""

from __future__ import annotations

from src.training.detector_diagnostics import (
    compare_filter_retention,
    evaluate_paired_promotion,
    matched_event_indices,
    score_detector_events,
)


class TestDetectorDiagnostics:
    """Count each reference once and prefer cardinality over nearest-neighbor greed."""

    def test_maximum_cardinality(self) -> None:
        refs = [{"t": t, "midi": 60} for t in (0.04, 0.1)]
        preds = [{"t": t, "midi": 60} for t in (0.06, 0.0)]
        assert matched_event_indices(preds, refs) == {0, 1}

    def test_duplicate_and_echo_retention(self) -> None:
        refs = [{"t": 0, "midi": 60, "string": 3, "fret": 5}]
        preds = refs * 2 + [dict(refs[0], t=0.3)]
        score = score_detector_events(preds, refs)
        assert score["pitch50"]["tp"] == 1
        assert score["pitch50"]["fp"] == 2
        report = compare_filter_retention(preds, refs, refs)
        assert report["matched_preserved"] == 1
        assert report["unmatched_removed"] == 2

    def test_pitch_match_does_not_imply_voicing_match(self) -> None:
        refs = [{"t": 0, "midi": 60, "string": 3, "fret": 5}]
        preds = [dict(refs[0], string=2, fret=10)]
        assert score_detector_events(preds, refs)["exact50"]["tp"] == 0


class TestPairedPromotion:
    """Promotion requires enough independent songs and conservative paired gains."""

    def test_positive_small_set_is_insufficient(self) -> None:
        rows = [
            dict(
                artist_key=str(i),
                invalid_events=0,
                baseline={"exact50": {"f1": 0.6}, "pitch50": {"f1": 0.7}},
                candidate={"exact50": {"f1": 0.65}, "pitch50": {"f1": 0.7}},
            )
            for i in range(12)
        ]
        assert not evaluate_paired_promotion(rows[:7])["passed"]
        assert evaluate_paired_promotion(rows)["passed"]
        rows[0]["candidate"]["exact50"]["f1"] = 0.5
        assert not evaluate_paired_promotion(rows)["passed"]

    def test_no_scores_cannot_promote(self) -> None:
        assert not evaluate_paired_promotion([])["passed"]
