from __future__ import annotations

import pytest
from src.training.release_metrics import evaluate_matched_releases


def note(t: float, d: float, fret: int = 24) -> dict:
    return {"t": t, "d": d, "string": 0, "fret": fret}


class TestMatchedReleases:
    def test_signed_early_late_and_tolerance_boundary(self):
        r = evaluate_matched_releases(
            [note(1, 0.1), note(2, 0.3), note(3, 0.25)],
            [note(1, 0.2), note(2, 0.2), note(3, 0.2)],
            end_time=5,
        )
        assert (r["early_over_50ms"], r["within_50ms"], r["late_over_50ms"]) == (
            1,
            1,
            1,
        )
        assert r["mean_signed_ms"] == pytest.approx(50 / 3)

    def test_onset_assignment_does_not_optimize_release(self):
        r = evaluate_matched_releases(
            [note(1, 0.9), note(1.03, 0.1)], [note(1.03, 0.9)], end_time=5
        )
        assert r["pairs"][0]["prediction_index"] == 1
        assert r["mean_signed_ms"] == pytest.approx(-800)

    def test_duplicate_starts_pair_in_input_order(self):
        r = evaluate_matched_releases(
            [note(1, 0.1), note(1, 0.3)], [note(1, 0.3), note(1, 0.1)], end_time=5
        )
        assert [p["prediction_index"] for p in r["pairs"]] == [0, 1]
        assert r["mean_absolute_ms"] == pytest.approx(200)

    def test_censoring_zero_duration_and_original_indices(self):
        r = evaluate_matched_releases(
            [note(5, 0.1), note(1, 0), note(4, 1)],
            [note(1, 0.1), note(4, 0.5)],
            end_time=5,
        )
        assert r["matched_events"] == 2
        assert r["eligible_release_pairs"] == 0
        assert r["excluded_pairs"] == {"zero_duration": 1, "right_censored": 1}
        assert r["excluded_outside_window_predictions"] == 1
        assert [p["prediction_index"] for p in r["pairs"]] == [1, 2]
        assert r["mean_absolute_ms"] is None

    def test_empty_does_not_claim_perfect_release(self):
        r = evaluate_matched_releases([], [], end_time=1)
        assert r["eligible_release_pairs"] == 0 and r["mean_absolute_ms"] is None

    @pytest.mark.parametrize("end", [0, -1, float("nan"), float("inf"), True])
    def test_rejects_invalid_window(self, end):
        with pytest.raises(ValueError):
            evaluate_matched_releases([], [], end_time=end)
