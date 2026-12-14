from __future__ import annotations

import os
from tempfile import TemporaryDirectory
from pathlib import Path

from src.pipeline.crawler import find_audio_files


def test_find_audio_files():
    """Verify that the crawler correctly finds nested audio files and returns absolute paths."""
    with TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        sub_dir1 = temp_path / "album_a"
        sub_dir2 = temp_path / "album_b" / "disc_1"
        audio_dir = temp_path / "bonus.wav"
        sub_dir1.mkdir(parents=True)
        sub_dir2.mkdir(parents=True)
        audio_dir.mkdir()

        file1 = sub_dir1 / "track1.wav"
        file2 = sub_dir2 / "track2.mp3"

        file3 = sub_dir1 / "cover.jpg"

        for f in (file1, file2, file3):
            f.write_text("mock data")

        results = find_audio_files(temp_dir)

        assert len(results) == 2

        assert str(file1.resolve()) in results
        assert str(file2.resolve()) in results
        assert str(file3.resolve()) not in results
        assert str(audio_dir.resolve()) not in results

        for p in results:
            assert isinstance(p, str)
            assert os.path.isabs(p)


def test_find_audio_files_invalid_dir(tmp_path: Path):
    """Verify crawler handles invalid directories gracefully."""
    missing_path = tmp_path / "missing"
    results = find_audio_files(str(missing_path))
    assert results == []
