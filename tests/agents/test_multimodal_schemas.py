"""Tests for multimodal QA Pydantic schemas and guitar constraints."""

from __future__ import annotations


from src.models.chart import NoteEvent, QAChartCorrection


class TestMultimodalSchemas:
    """Validate physical guitar constraints and schema serialization."""

    def test_note_event_valid_guitar_ranges(self) -> None:
        note = NoteEvent(
            t=1.5,
            d=0.5,
            string=0,
            fret=12,
            expectedMidi=64.0,
        )
        assert note.t == 1.5
        assert note.d == 0.5
        assert note.string == 0
        assert note.fret == 12
        assert note.expectedMidi == 64.0

    def test_qa_chart_correction_structure(self) -> None:
        correction = QAChartCorrection(
            corrections=[
                NoteEvent(t=0.0, d=0.25, string=1, fret=5, expectedMidi=50.0),
                NoteEvent(t=0.5, d=0.25, string=2, fret=7, expectedMidi=57.0),
            ],
            confidence=0.95,
            reasoning="Harmonic alignment correction",
        )
        assert len(correction.corrections) == 2
        assert correction.confidence == 0.95
        assert correction.reasoning == "Harmonic alignment correction"
