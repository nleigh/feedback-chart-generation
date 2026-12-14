"""Unit tests for canonical chart data models and 20-vs-24 fret schemas."""

from __future__ import annotations

import pytest

from src.models.chart import (
    CanonicalArrangement,
    CanonicalChordTemplate,
    CanonicalNote,
    QAChartCorrection,
    QAChartPatch,
    QANoteModification,
    Tuning,
)


class TestChartModels:
    """Test suite for canonical chart and note data representations."""

    def test_tuning_open_pitches_standard_e(self) -> None:
        """Test Standard E open string pitch calculation."""
        tuning = Tuning(offsets=[0, 0, 0, 0, 0, 0], name="Standard E")
        assert tuning.get_open_midi_pitches() == [40, 45, 50, 55, 59, 64]

    def test_tuning_drop_d(self) -> None:
        """Test Drop D tuning semitone offset calculation."""
        tuning = Tuning(offsets=[-2, 0, 0, 0, 0, 0], name="Drop D")
        assert tuning.get_open_midi_pitches() == [38, 45, 50, 55, 59, 64]

    def test_tuning_validation_rejects_non_six_strings(self) -> None:
        """Test that tuning requires exactly 6 strings."""
        with pytest.raises(ValueError, match="exactly 6 string offsets"):
            Tuning(offsets=[0, 0, 0, 0])

    def test_chord_template_valid_and_invalid(self) -> None:
        """Test chord template instantiation and validation."""
        template = CanonicalChordTemplate(
            chord_id=1,
            name="A5",
            frets=[-1, 0, 2, 2, -1, -1],
            fingers=[-1, 1, 2, 3, -1, -1],
        )
        assert template.name == "A5"
        assert len(template.frets) == 6

        with pytest.raises(ValueError, match="length 6"):
            CanonicalChordTemplate(chord_id=2, name="Bad", frets=[0, 1])

    def test_canonical_note_and_techniques(self) -> None:
        """Test canonical note fields and technique preservation."""
        note = CanonicalNote(
            t=1.25,
            d=0.5,
            string=1,
            fret=24,
            expectedMidi=69.0,
            techniques=["hammer_on", "vibrato"],
            slide_to_fret=22,
        )
        assert note.fret == 24
        assert note.techniques == ["hammer_on", "vibrato"]
        assert note.slide_to_fret == 22

        d = note.to_dict()
        assert d["time"] == 1.25
        assert d["sustain"] == 0.5
        assert d["string"] == 1
        assert d["fret"] == 24
        assert d["expectedMidi"] == 69.0
        assert d["techniques"] == ["hammer_on", "vibrato"]

    def test_canonical_note_fret_bounds(self) -> None:
        """Test that fret accepts 0-24 and rejects out of bounds."""
        note_open = CanonicalNote(t=0.0, string=0, fret=0)
        assert note_open.fret == 0

        note_24 = CanonicalNote(t=0.0, string=0, fret=24)
        assert note_24.fret == 24

        with pytest.raises(ValueError):
            CanonicalNote(t=0.0, string=0, fret=25)

        with pytest.raises(ValueError):
            CanonicalNote(t=0.0, string=0, fret=-1)

    def test_canonical_arrangement_to_note_dicts_with_max_frets_filter(self) -> None:
        """Test filtering notes exceeding max_frets for 20-fret CRNN target generation."""
        note_low = CanonicalNote(t=1.0, string=0, fret=5)
        note_high = CanonicalNote(t=2.0, string=0, fret=22)

        arrangement = CanonicalArrangement(
            title="Test Song",
            artist="Test Artist",
            notes=[note_low, note_high],
        )

        all_notes = arrangement.to_note_dicts()
        assert len(all_notes) == 2

        crnn_notes = arrangement.to_note_dicts(max_frets=20)
        assert len(crnn_notes) == 1
        assert crnn_notes[0]["fret"] == 5

    def test_qa_chart_correction_model(self) -> None:
        """Test QAChartCorrection schema validation."""
        correction = QAChartCorrection(
            corrections=[
                CanonicalNote(t=1.5, d=0.25, string=0, fret=5, expectedMidi=45.0)
            ],
            confidence=0.92,
            reasoning="Corrected fret pitch based on fundamental frequency.",
        )
        assert len(correction.corrections) == 1
        assert correction.confidence == 0.92
        assert "Corrected" in correction.reasoning

    def test_qa_chart_patch_defaults(self) -> None:
        """Test QAChartPatch accepts an empty no-op diff."""
        patch = QAChartPatch()
        assert patch.removed_indices == []
        assert patch.modifications == []
        assert patch.added_notes == []
        assert patch.confidence is None

    def test_qa_chart_patch_full(self) -> None:
        """Test QAChartPatch with removals, modifications, and additions."""
        patch = QAChartPatch(
            removed_indices=[3],
            modifications=[QANoteModification(index=0, fret=5)],
            added_notes=[CanonicalNote(t=2.1, d=0.25, string=1, fret=7)],
            confidence=0.9,
            reasoning="Fixed chart.",
        )
        assert patch.removed_indices == [3]
        assert patch.modifications[0].fret == 5
        assert patch.added_notes[0].t == 2.1

    def test_qa_note_modification_bounds(self) -> None:
        """Test modification field validation."""
        with pytest.raises(ValueError):
            QANoteModification(index=-1)
        with pytest.raises(ValueError):
            QANoteModification(index=0, fret=25)
        with pytest.raises(ValueError):
            QANoteModification(index=0, string=6)
