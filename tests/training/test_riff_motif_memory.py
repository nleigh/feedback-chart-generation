"""Tests for song-level context and riff motif memory injection."""

from __future__ import annotations


from src.models.chart import CanonicalNote
from src.training.riff_motif_memory import RiffMotifMemory


class TestRiffMotifMemory:
    """Validate motif registration, pattern retrieval, and repetition tracking."""

    def test_register_and_retrieve_motif(self) -> None:
        memory = RiffMotifMemory(similarity_threshold=0.8)

        verse_notes = [
            CanonicalNote(t=0.0, d=0.5, string=0, fret=5),
            CanonicalNote(t=0.5, d=0.5, string=0, fret=7),
            CanonicalNote(t=1.0, d=0.5, string=1, fret=5),
        ]

        memory.register_motif("verse_riff", verse_notes, start_time=0.0, duration=1.5)
        assert len(memory.motifs) == 1

        # Query identical riff in Verse 2
        verse_2_notes = [
            CanonicalNote(t=16.0, d=0.5, string=0, fret=5),
            CanonicalNote(t=16.5, d=0.5, string=0, fret=7),
            CanonicalNote(t=17.0, d=0.5, string=1, fret=5),
        ]

        matched = memory.find_matching_motif(verse_2_notes)
        assert matched is not None
        assert matched.motif_id == "verse_riff"
        assert matched.repetition_count == 2

    def test_invalid_similarity_threshold(self) -> None:
        import pytest

        with pytest.raises(ValueError):
            RiffMotifMemory(similarity_threshold=-0.1)
        with pytest.raises(ValueError):
            RiffMotifMemory(similarity_threshold=1.1)
