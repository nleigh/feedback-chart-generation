from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.audio.metadata_extractor import extract_audio_metadata, parse_filename_and_path
from src.models.metadata import SongMetadata


def test_parse_filename_and_path_track_prefix() -> None:
    path = "G:/Music/Damien Rice/Albums/[2002] - O/03 - The Blower's Daughter.mp3"
    result = parse_filename_and_path(path)
    assert result["title"] == "The Blower's Daughter"
    assert result["album"] == "O"
    assert result["year"] == 2002


def test_parse_filename_and_path_artist_dash_title() -> None:
    path = "/path/to/Nirvana - Smells Like Teen Spirit.wav"
    result = parse_filename_and_path(path)
    assert result["artist"] == "Nirvana"
    assert result["title"] == "Smells Like Teen Spirit"


def test_extract_audio_metadata_fallback() -> None:
    meta = extract_audio_metadata("unknown_file.mp3")
    assert isinstance(meta, SongMetadata)
    assert meta.title == "unknown_file"
    assert meta.artist == "Unknown Artist"
    assert meta.year == 2000
    assert meta.tempo == 120.0


@patch("src.audio.metadata_extractor.av")
def test_extract_audio_metadata_from_pyav(mock_av) -> None:
    mock_container = MagicMock()
    mock_container.metadata = {
        "title": "Custom Song",
        "artist": "Custom Band",
        "album": "Custom Album",
        "date": "2015-06-01",
    }
    mock_av.open.return_value = mock_container

    meta = extract_audio_metadata("/some/audio.flac")
    assert meta.title == "Custom Song"
    assert meta.artist == "Custom Band"
    assert meta.album == "Custom Album"
    assert meta.year == 2015
