"""Tests for src/dsp/scoring.py."""

from __future__ import annotations

from src.dsp.scoring import PlayAlongScoreEngine


class TestPlayAlongScoreEngine:
    """Test suite for PlayAlongScoreEngine hit evaluation and scoring."""

    def test_initialization_defaults(self) -> None:
        """Test default scoring engine initialization."""
        engine = PlayAlongScoreEngine()
        assert engine.score == 0
        assert engine.streak == 0
        assert engine.multiplier == 1
        assert engine.get_accuracy_percentage() == 100.0

    def test_perfect_hit_evaluation(self) -> None:
        """Test PERFECT note hit scoring and streak increment."""
        engine = PlayAlongScoreEngine()
        eval_res = engine.evaluate_note_hit(
            detected_midi=40, target_midi=40, cents_offset=5.0, time_delta_ms=10.0
        )

        assert eval_res.rating == "PERFECT"
        assert eval_res.points == 100
        assert engine.score == 100
        assert engine.streak == 1
        assert engine.multiplier == 1

    def test_good_hit_evaluation(self) -> None:
        """Test GOOD note hit scoring."""
        engine = PlayAlongScoreEngine()
        eval_res = engine.evaluate_note_hit(
            detected_midi=40, target_midi=40, cents_offset=25.0, time_delta_ms=35.0
        )

        assert eval_res.rating == "GOOD"
        assert eval_res.points == 50
        assert engine.score == 50

    def test_miss_hit_evaluation_resets_streak(self) -> None:
        """Test MISS evaluation resets streak and multiplier."""
        engine = PlayAlongScoreEngine()
        # Build up streak
        for _ in range(12):
            engine.evaluate_note_hit(40, 40, cents_offset=0.0, time_delta_ms=0.0)

        assert engine.streak == 12
        assert engine.multiplier == 2

        miss_res = engine.evaluate_note_hit(40, 42, cents_offset=0.0, time_delta_ms=0.0)

        assert miss_res.rating == "MISS"
        assert engine.streak == 0
        assert engine.multiplier == 1

    def test_accuracy_percentage_calculation(self) -> None:
        """Test accurate calculation of accuracy percentage."""
        engine = PlayAlongScoreEngine()
        engine.evaluate_note_hit(40, 40)
        engine.evaluate_note_hit(40, 40)
        engine.evaluate_note_hit(40, 40)
        engine.evaluate_note_hit(40, 45)  # Miss

        assert engine.get_accuracy_percentage() == 75.0
