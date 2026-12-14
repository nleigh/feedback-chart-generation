"""Tests for tablature metrics, per-song diagnostic evaluation, and model acceptance gates."""

from __future__ import annotations

import pytest
import torch

from src.training.metrics import (
    CorpusEvaluationReport,
    SongTablatureMetrics,
    calculate_metrics,
    evaluate_corpus_predictions,
    evaluate_song_tablature,
    evaluate_thinking_generation,
    parse_thinking_response,
    tablature_metrics,
)


def test_calculate_metrics_perfect() -> None:
    """Test precision, recall, and F1 on perfect predictions."""
    preds = torch.tensor([[1, 0, 1], [0, 1, 0]])
    targets = torch.tensor([[1, 0, 1], [0, 1, 0]])

    metrics = calculate_metrics(preds, targets)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)


def test_calculate_metrics_completely_wrong() -> None:
    """Test metrics on completely mismatched predictions."""
    preds = torch.tensor([[1, 0, 1], [0, 1, 0]])
    targets = torch.tensor([[0, 1, 0], [1, 0, 1]])

    metrics = calculate_metrics(preds, targets)
    assert metrics["precision"] == pytest.approx(0.0)
    assert metrics["recall"] == pytest.approx(0.0)
    assert metrics["f1"] == pytest.approx(0.0)


def test_calculate_metrics_partial() -> None:
    """Test metrics on partially matching predictions."""
    preds = torch.tensor([1, 1, 1, 1, 0])
    targets = torch.tensor([1, 1, 1, 0, 1])

    metrics = calculate_metrics(preds, targets)
    assert metrics["precision"] == pytest.approx(0.75)
    assert metrics["recall"] == pytest.approx(0.75)
    assert metrics["f1"] == pytest.approx(0.75)


def test_calculate_metrics_zero_division() -> None:
    """Test zero division safety on empty tensors."""
    preds = torch.tensor([0, 0, 0])
    targets = torch.tensor([0, 0, 0])

    metrics = calculate_metrics(preds, targets)
    assert metrics["precision"] == pytest.approx(0.0)
    assert metrics["recall"] == pytest.approx(0.0)
    assert metrics["f1"] == pytest.approx(0.0)


def test_tablature_metrics_allow_small_onset_offset() -> None:
    """Test onset tolerance matching within 1 frame."""
    predictions = torch.zeros(5, 6, 20)
    targets = torch.zeros_like(predictions)
    predictions[2, 0, 3] = 1
    targets[1, 0, 3] = 1

    metrics = tablature_metrics(predictions, targets, onset_tolerance_frames=1)
    assert metrics["onset_f1"] == pytest.approx(1.0)
    assert metrics["playability_violation_rate"] == pytest.approx(0.0)


def test_tablature_metrics_detect_playability_violation() -> None:
    """Test detection of simultaneous multi-fret and wide fret-span violations."""
    predictions = torch.zeros(1, 6, 20)
    predictions[0, 0, 1] = 1
    predictions[0, 0, 2] = 1
    predictions[0, 1, 12] = 1

    metrics = tablature_metrics(predictions, predictions)
    assert metrics["playability_violation_rate"] == pytest.approx(1.0)


class TestPerSongAndCorpusAcceptance:
    """Tests for per-song metric generation and corpus acceptance decisions."""

    def test_evaluate_song_tablature(self) -> None:
        """Test per-song diagnostic metrics breakdown and false additions."""
        preds = torch.zeros(10, 6, 24)
        targets = torch.zeros(10, 6, 24)

        preds[2, 0, 5] = 1
        targets[2, 0, 5] = 1

        preds[5, 1, 7] = 1  # False addition

        metrics = evaluate_song_tablature(
            song_id="song_01",
            predictions=preds,
            targets=targets,
            latency_ms=12.5,
            peak_vram_mb=450.0,
        )

        assert isinstance(metrics, SongTablatureMetrics)
        assert metrics.song_id == "song_01"
        assert metrics.string_fret_recall == pytest.approx(1.0)
        assert metrics.string_fret_precision == pytest.approx(0.5)
        assert metrics.false_additions_count == 1
        assert metrics.total_predicted_notes == 2
        assert metrics.total_target_notes == 1
        assert metrics.latency_ms == 12.5
        assert metrics.peak_vram_mb == 450.0

    def test_evaluate_corpus_predictions_go_decision(self) -> None:
        """Test that improving F1 by >= 3% without playability penalty grants a GO decision."""
        preds_base = torch.zeros(10, 6, 20)
        targets = torch.zeros(10, 6, 20)
        targets[0, 0, 2] = 1
        targets[5, 1, 5] = 1

        # Baseline: 50% F1
        preds_base[0, 0, 2] = 1
        base_report = evaluate_corpus_predictions(
            per_song_data={"song_a": (preds_base, targets)},
            model_id="baseline_crnn",
        )

        # Candidate: 100% F1
        preds_cand = targets.clone()
        cand_report = evaluate_corpus_predictions(
            per_song_data={"song_a": (preds_cand, targets)},
            model_id="candidate_gemma",
            baseline_report=base_report,
            min_f1_improvement=0.03,
        )

        assert isinstance(cand_report, CorpusEvaluationReport)
        assert cand_report.decision == "GO"
        assert cand_report.aggregate_metrics["mean_string_fret_f1"] == pytest.approx(
            1.0
        )
        assert "satisfies all acceptance criteria" in cand_report.decision_reasons[0]

    def test_evaluate_corpus_predictions_no_go_decision_on_subpar_f1(self) -> None:
        """Test that insufficient F1 improvement triggers a NO_GO decision."""
        targets = torch.zeros(10, 6, 20)
        targets[0, 0, 2] = 1
        targets[5, 1, 5] = 1

        preds_base = targets.clone()
        base_report = evaluate_corpus_predictions(
            per_song_data={"song_a": (preds_base, targets)},
            model_id="baseline_crnn",
        )

        # Candidate identical to baseline (0% gain < 3% requirement)
        cand_report = evaluate_corpus_predictions(
            per_song_data={"song_a": (preds_base, targets)},
            model_id="candidate_gemma",
            baseline_report=base_report,
            min_f1_improvement=0.03,
        )

        assert cand_report.decision == "NO_GO"
        assert any(
            "below the required improvement threshold" in r
            for r in cand_report.decision_reasons
        )


class TestThinkingAdapterEvaluation:
    """Tests for parse_thinking_response and evaluate_thinking_generation."""

    def test_parse_thinking_response_with_think_tags(self) -> None:
        completion = (
            "<think>\n1. Filter pitch bleeding\n2. Adjust fret 5\n</think>\n"
            '```json\n[{"t": 1.0, "fret": 5}]\n```'
        )
        reasoning, json_payload = parse_thinking_response(completion)
        assert reasoning == "1. Filter pitch bleeding\n2. Adjust fret 5"
        assert json_payload == '[{"t": 1.0, "fret": 5}]'

    def test_parse_thinking_response_no_think_tags(self) -> None:
        completion = '[{"t": 1.0, "fret": 5}]'
        reasoning, json_payload = parse_thinking_response(completion)
        assert reasoning == ""
        assert json_payload == '[{"t": 1.0, "fret": 5}]'

    def test_parse_thinking_response_empty_string(self) -> None:
        reasoning, json_payload = parse_thinking_response("")
        assert reasoning == ""
        assert json_payload == ""

    def test_evaluate_thinking_generation_valid(self) -> None:
        completion = (
            "<think>Analyzing audio window</think>\n"
            '{"corrections": [{"t": 2.5, "string": 0, "fret": 7}]}'
        )
        eval_result = evaluate_thinking_generation(completion)
        assert eval_result["has_reasoning"] is True
        assert eval_result["reasoning"] == "Analyzing audio window"
        assert eval_result["is_valid_json"] is True
        assert eval_result["mode_collapsed"] is False
        assert eval_result["json_data"] == {
            "corrections": [{"t": 2.5, "string": 0, "fret": 7}]
        }

    def test_evaluate_thinking_generation_mode_collapsed(self) -> None:
        completion = '{"corrections": []}'
        eval_result = evaluate_thinking_generation(completion)
        assert eval_result["has_reasoning"] is False
        assert eval_result["mode_collapsed"] is True

    def test_evaluate_thinking_generation_invalid_json(self) -> None:
        completion = "<think>Step 1</think>\nNot valid json"
        eval_result = evaluate_thinking_generation(completion)
        assert eval_result["has_reasoning"] is True
        assert eval_result["is_valid_json"] is False
        assert eval_result["mode_collapsed"] is True


class TestOneToOneOnsetMetrics:
    """Tests for deterministic one-to-one onset matching and boundary invariants."""

    def test_known_counterexample_is_bounded_and_single_match(self) -> None:
        """Test the P0-4 counterexample: 1 prediction between 2 targets must not yield F1 > 1."""
        from src.training.metrics import (
            compute_onset_f1_at_tolerance,
            match_onsets_one_to_one,
        )

        pred_onsets = torch.zeros(3, 6, 20, dtype=torch.bool)
        target_onsets = torch.zeros(3, 6, 20, dtype=torch.bool)

        target_onsets[0, 0, 1] = True
        pred_onsets[1, 0, 1] = True
        target_onsets[2, 0, 1] = True

        tp, matched_p, matched_t = match_onsets_one_to_one(
            pred_onsets, target_onsets, tolerance_frames=1
        )
        assert tp == 1
        assert matched_p.sum().item() == 1
        assert matched_t.sum().item() == 1

        f1 = compute_onset_f1_at_tolerance(
            pred_onsets, target_onsets, tolerance_frames=1
        )
        assert f1 == pytest.approx(2.0 / 3.0)
        assert 0.0 <= f1 <= 1.0

    def test_reverse_counterexample_one_target_two_predictions(self) -> None:
        """Test 1 target between 2 predictions matches at most once."""
        from src.training.metrics import (
            compute_onset_f1_at_tolerance,
            match_onsets_one_to_one,
        )

        pred_onsets = torch.zeros(3, 6, 20, dtype=torch.bool)
        target_onsets = torch.zeros(3, 6, 20, dtype=torch.bool)

        pred_onsets[0, 0, 1] = True
        target_onsets[1, 0, 1] = True
        pred_onsets[2, 0, 1] = True

        tp, matched_p, matched_t = match_onsets_one_to_one(
            pred_onsets, target_onsets, tolerance_frames=1
        )
        assert tp == 1
        assert matched_p.sum().item() == 1
        assert matched_t.sum().item() == 1

        f1 = compute_onset_f1_at_tolerance(
            pred_onsets, target_onsets, tolerance_frames=1
        )
        assert f1 == pytest.approx(2.0 / 3.0)
        assert 0.0 <= f1 <= 1.0

    def test_exact_match_prioritized_over_offset(self) -> None:
        """Test exact temporal coincidence (distance 0) takes priority over offset match."""
        from src.training.metrics import match_onsets_one_to_one

        pred_onsets = torch.zeros(4, 6, 20, dtype=torch.bool)
        target_onsets = torch.zeros(4, 6, 20, dtype=torch.bool)

        target_onsets[1, 0, 5] = True
        target_onsets[2, 0, 5] = True
        pred_onsets[1, 0, 5] = True

        tp, matched_p, matched_t = match_onsets_one_to_one(
            pred_onsets, target_onsets, tolerance_frames=1
        )
        assert tp == 1
        assert matched_t[1, 0, 5].item() is True
        assert matched_t[2, 0, 5].item() is False

    def test_channel_isolation_prevents_cross_string_or_fret_matches(self) -> None:
        """Test onsets on different strings or frets never match each other."""
        from src.training.metrics import match_onsets_one_to_one

        pred_onsets = torch.zeros(3, 6, 20, dtype=torch.bool)
        target_onsets = torch.zeros(3, 6, 20, dtype=torch.bool)

        target_onsets[1, 0, 5] = True
        pred_onsets[1, 0, 6] = True  # Different fret
        pred_onsets[1, 1, 5] = True  # Different string

        tp, _, _ = match_onsets_one_to_one(
            pred_onsets, target_onsets, tolerance_frames=1
        )
        assert tp == 0

    def test_empty_onsets_produce_zero_without_error(self) -> None:
        """Test completely empty tensors produce zero metrics safely."""
        from src.training.metrics import (
            compute_onset_f1_at_tolerance,
            match_onsets_one_to_one,
        )

        empty = torch.zeros(10, 6, 20, dtype=torch.bool)
        nonempty = torch.zeros(10, 6, 20, dtype=torch.bool)
        nonempty[2, 0, 0] = True

        tp, _, _ = match_onsets_one_to_one(empty, empty)
        assert tp == 0

        assert compute_onset_f1_at_tolerance(empty, empty) == 0.0
        assert compute_onset_f1_at_tolerance(empty, nonempty) == 0.0
        assert compute_onset_f1_at_tolerance(nonempty, empty) == 0.0

    def test_metrics_remain_bounded_on_random_distributions(self) -> None:
        """Test precision, recall, and F1 remain in [0, 1] on randomized onset matrices."""
        from src.training.metrics import (
            compute_onset_f1_at_tolerance,
            tablature_metrics,
        )

        gen = torch.Generator().manual_seed(1337)
        for _ in range(10):
            preds = (torch.rand(30, 6, 20, generator=gen) > 0.85).float()
            targets = (torch.rand(30, 6, 20, generator=gen) > 0.85).float()

            for tol in (0, 1, 2, 4):
                f1 = compute_onset_f1_at_tolerance(preds, targets, tolerance_frames=tol)
                assert 0.0 <= f1 <= 1.0

            res = tablature_metrics(preds, targets, onset_tolerance_frames=1)
            assert 0.0 <= res["string_fret_precision"] <= 1.0
            assert 0.0 <= res["string_fret_recall"] <= 1.0
            assert 0.0 <= res["string_fret_f1"] <= 1.0
            assert 0.0 <= res["onset_f1"] <= 1.0
            assert 0.0 <= res["playability_violation_rate"] <= 1.0
