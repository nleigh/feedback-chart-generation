"""Compare onset matching to an independent exhaustive assignment oracle."""

from __future__ import annotations

from itertools import product

import pytest
import torch

from src.training.metrics import (
    ONSET_METRIC_VERSION,
    CorpusEvaluationReport,
    _match_sorted_onsets,
    compute_onset_f1_at_tolerance,
    evaluate_corpus_predictions,
    match_onsets_one_to_one,
)


def _oracle(
    predictions: tuple[int, ...], targets: tuple[int, ...], tolerance: int
) -> tuple[int, int]:
    if not targets:
        return 0, 0
    target, *remaining = targets
    best = _oracle(predictions, tuple(remaining), tolerance)
    for index, prediction in enumerate(predictions):
        if abs(prediction - target) <= tolerance:
            count, cost = _oracle(
                predictions[:index] + predictions[index + 1 :],
                tuple(remaining),
                tolerance,
            )
            candidate = count + 1, cost + abs(prediction - target)
            if (candidate[0], -candidate[1]) > (best[0], -best[1]):
                best = candidate
    return best


class TestOptimalOnsetMatching:
    """Verify matching cardinality, timing cost, isolation and provenance."""

    def test_review_counterexample_matches_both_notes(self) -> None:
        """Nearest-pair greediness must not steal a target needed by another note."""
        predictions = torch.zeros(5, 1, 1, dtype=torch.bool)
        targets = torch.zeros_like(predictions)
        predictions[[0, 3], 0, 0] = True
        targets[[2, 4], 0, 0] = True
        count, matched_p, matched_t = match_onsets_one_to_one(predictions, targets, 2)
        assert count == 2
        assert torch.equal(matched_p, predictions)
        assert torch.equal(matched_t, targets)
        assert compute_onset_f1_at_tolerance(predictions, targets, 2) == pytest.approx(
            1
        )

    def test_every_five_frame_case_matches_assignment_oracle(self) -> None:
        """Enumerate 5,120 input/tolerance cases including arbitrary crossed pairings."""
        subsets = [tuple(i for i in range(5) if mask & (1 << i)) for mask in range(32)]
        for predictions, targets, tolerance in product(subsets, subsets, range(5)):
            pairs = _match_sorted_onsets(list(predictions), list(targets), tolerance)
            count, cost = len(pairs), sum(abs(p - t) for p, t in pairs)
            assert (count, cost) == _oracle(predictions, targets, tolerance), (
                predictions,
                targets,
                tolerance,
                pairs,
            )
            assert len({p for p, _ in pairs}) == count
            assert len({t for _, t in pairs}) == count
            assert all(
                p in predictions and t in targets and abs(p - t) <= tolerance
                for p, t in pairs
            )
            assert pairs == _match_sorted_onsets(
                list(predictions), list(targets), tolerance
            )

    def test_minimum_distance_and_deterministic_ties(self) -> None:
        """Within the largest matching, prefer minimum total timing error."""
        assert _match_sorted_onsets([0, 4], [3], 4) == [(4, 3)]
        assert _match_sorted_onsets([0, 2], [1], 1) == [(0, 1)]
        assert _match_sorted_onsets([1], [0, 2], 1) == [(1, 0)]

    def test_dense_long_track_does_not_require_all_pair_candidates(self) -> None:
        """A narrow tolerance handles long tracks while retaining exact matches."""
        frames = list(range(10000))
        pairs = _match_sorted_onsets(frames, frames, 1)
        assert pairs == list(zip(frames, frames))

    def test_channels_stay_isolated_and_masks_keep_device(self) -> None:
        """Optimal matching cannot borrow predictions from another string or fret."""
        predictions = torch.zeros(5, 2, 2, dtype=torch.bool)
        targets = torch.zeros_like(predictions)
        predictions[[0, 3], 0, 0] = True
        targets[[2, 4], 0, 0] = True
        predictions[2, 1, 0] = True
        targets[2, 0, 1] = True
        count, matched_p, matched_t = match_onsets_one_to_one(predictions, targets, 2)
        assert count == 2
        assert not matched_p[2, 1, 0]
        assert not matched_t[2, 0, 1]
        assert matched_p.device == predictions.device
        assert matched_t.device == targets.device

    def test_new_reports_are_versioned_without_relabeling_history(self) -> None:
        """Loading historical metrics must not assign the current matcher version."""
        notes = torch.zeros(5, 1, 2)
        notes[1, 0, 1] = 1
        report = evaluate_corpus_predictions({"song": (notes, notes)}, "test")
        assert report.onset_metric_version == ONSET_METRIC_VERSION
        assert (
            report.per_song_metrics["song"].onset_metric_version == ONSET_METRIC_VERSION
        )
        data = report.model_dump()
        data.pop("onset_metric_version")
        data["per_song_metrics"]["song"].pop("onset_metric_version")
        historical = CorpusEvaluationReport.model_validate(data)
        assert historical.onset_metric_version is None
        assert historical.per_song_metrics["song"].onset_metric_version is None

    @pytest.mark.parametrize("version", [None, "nearest-pair-v1"])
    def test_incompatible_baseline_cannot_claim_onset_gain(self, version) -> None:
        """Do not subtract scores computed by different matching algorithms."""
        notes = torch.zeros(5, 1, 2)
        notes[1, 0, 1] = 1
        baseline = evaluate_corpus_predictions({"song": (notes, notes)}, "baseline")
        baseline.onset_metric_version = version
        result = evaluate_corpus_predictions(
            {"song": (notes, notes)},
            "new",
            baseline_report=baseline,
            min_f1_improvement=0,
        )
        assert result.decision == "NO_GO"
        assert "onset_f1_diff" not in result.baseline_comparisons["baseline"]
        assert any("metric version" in reason for reason in result.decision_reasons)
