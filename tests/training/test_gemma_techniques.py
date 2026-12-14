"""Tests for guitar techniques and articulation modeling."""

from __future__ import annotations

from src.models.chart import CanonicalNote, CanonicalArrangement


class TestGemmaTechniques:
    """Validate technique modeling, bend/slide attributes, and serialization."""

    def test_canonical_note_with_techniques(self) -> None:
        note = CanonicalNote(
            t=1.0,
            d=0.5,
            string=2,
            fret=7,
            expectedMidi=57.0,
            techniques=("hammer_on", "vibrato"),
            bend_value=1.5,
            slide_to_fret=9,
        )
        assert "hammer_on" in note.techniques
        assert "vibrato" in note.techniques
        assert note.bend_value == 1.5
        assert note.slide_to_fret == 9

        data = note.to_dict()
        assert data["techniques"] == ["hammer_on", "vibrato"]
        assert data["bend_value"] == 1.5
        assert data["slide_to_fret"] == 9

    def test_arrangement_roundtrip_with_articulations(self) -> None:
        notes = [
            CanonicalNote(
                t=0.0,
                d=0.25,
                string=0,
                fret=5,
                techniques=("palm_mute",),
            ),
            CanonicalNote(
                t=0.5,
                d=0.5,
                string=1,
                fret=7,
                techniques=("slide_up",),
                slide_to_fret=9,
            ),
        ]
        arrangement = CanonicalArrangement(
            arrangement_name="Lead",
            notes=notes,
        )
        assert len(arrangement.notes) == 2
        assert list(arrangement.notes[0].techniques) == ["palm_mute"]
        assert arrangement.notes[1].slide_to_fret == 9
