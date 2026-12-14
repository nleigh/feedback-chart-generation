"""Tests for confidence-gated Gemma post-CRNN corrector."""

from __future__ import annotations


from src.models.chart import NoteEvent, QAChartCorrection
from src.pipeline.gemma_corrector import GemmaCorrector


class TestGemmaCorrector:
    """Validate feature gating, confidence thresholds, and safe fallbacks."""

    def test_disabled_by_default_returns_original_notes(self) -> None:
        corrector = GemmaCorrector()
        assert corrector.enabled is False

        original = [NoteEvent(t=1.0, d=0.5, string=0, fret=5, expectedMidi=45.0)]
        qa = QAChartCorrection(
            corrections=[NoteEvent(t=1.0, d=0.5, string=0, fret=6, expectedMidi=46.0)],
            confidence=0.99,
            reasoning="Pitch shift",
        )

        result = corrector.apply_corrections(original, qa)
        assert result.is_modified is False
        assert result.notes == original
        assert result.decisions[0].status == "fallback"
        assert result.decisions[0].corrected_notes_count == 0

    def test_low_confidence_rejects_corrections(self) -> None:
        corrector = GemmaCorrector(enabled=True, confidence_threshold=0.90)
        original = [NoteEvent(t=1.0, d=0.5, string=0, fret=5, expectedMidi=45.0)]
        qa = QAChartCorrection(
            corrections=[NoteEvent(t=1.0, d=0.5, string=0, fret=6, expectedMidi=46.0)],
            confidence=0.75,
            reasoning="Uncertain correction",
        )

        result = corrector.apply_corrections(original, qa)
        assert result.is_modified is False
        assert result.notes == original
        assert result.decisions[0].status == "rejected"
        assert result.decisions[0].corrected_notes_count == 1

    def test_high_confidence_accepts_corrections(self) -> None:
        corrector = GemmaCorrector(enabled=True, confidence_threshold=0.85)
        original = [NoteEvent(t=1.0, d=0.5, string=0, fret=5, expectedMidi=45.0)]
        corrected = [NoteEvent(t=1.0, d=0.5, string=0, fret=7, expectedMidi=47.0)]
        qa = QAChartCorrection(
            corrections=corrected,
            confidence=0.95,
            reasoning="Auditory harmonic confirmed 7th fret",
        )

        result = corrector.apply_corrections(original, qa)
        assert result.is_modified is True
        assert result.notes == corrected
        assert result.decisions[0].status == "accepted"
