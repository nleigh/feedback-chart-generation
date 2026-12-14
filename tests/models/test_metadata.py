from __future__ import annotations

import pytest

from src.models.metadata import SongMetadata


class TestSongMetadata:
    """Validation suite for the SongMetadata Pydantic model."""

    def test_valid_construction(self) -> None:
        song = SongMetadata(
            title="Master of Puppets",
            artist="Metallica",
            album="Master of Puppets",
            year=1986,
            tempo=212.0,
        )
        assert song.title == "Master of Puppets"
        assert song.artist == "Metallica"
        assert song.album == "Master of Puppets"
        assert song.year == 1986
        assert song.tempo == 212.0

    def test_fields_are_correctly_typed(self) -> None:
        song = SongMetadata(
            title="Enter Sandman",
            artist="Metallica",
            album="Metallica",
            year=1991,
            tempo=157.0,
        )
        assert isinstance(song.title, str)
        assert isinstance(song.artist, str)
        assert isinstance(song.album, str)
        assert isinstance(song.year, int)
        assert isinstance(song.tempo, float)

    def test_year_range_validation(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SongMetadata(
                title="Bad Year",
                artist="Test",
                album="Test",
                year=1800,
                tempo=120.0,
            )

        with pytest.raises(ValidationError):
            SongMetadata(
                title="Bad Year",
                artist="Test",
                album="Test",
                year=2200,
                tempo=120.0,
            )

    def test_tempo_positive(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            SongMetadata(
                title="Bad Tempo",
                artist="Test",
                album="Test",
                year=2000,
                tempo=-10.0,
            )

        with pytest.raises(ValidationError):
            SongMetadata(
                title="Bad Tempo",
                artist="Test",
                album="Test",
                year=2000,
                tempo=0.0,
            )

    def test_model_dump_produces_dict(self) -> None:
        song = SongMetadata(
            title="Black Mass",
            artist="Meshuggah",
            album="Destroy Erase Improve",
            year=1995,
            tempo=100.0,
        )
        data = song.model_dump()
        assert data["title"] == "Black Mass"
        assert data["year"] == 1995

    def test_json_schema_contains_example(self) -> None:
        schema = SongMetadata.model_json_schema()
        example = schema.get("example")
        assert example is not None
        assert "title" in example
        assert "artist" in example
        assert "year" in example
        assert "tempo" in example
