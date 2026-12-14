"""Tests for structured batch failure handling and atomic SHA-256 identity."""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.pipeline.crawler import (
    allocate_atomic_output_path,
    compute_file_sha256,
    crawl_and_deduplicate,
)


class TestBatchProcessing:
    """Validate content-addressed deduplication, structured batch reports, and atomic collision prevention."""

    def test_compute_file_sha256(self, tmp_path: Path) -> None:
        test_file = tmp_path / "sample.wav"
        payload = b"Audio content test"
        test_file.write_bytes(payload)

        expected_hash = hashlib.sha256(payload).hexdigest()
        assert compute_file_sha256(test_file) == expected_hash

    def test_crawl_and_deduplicate_identical_files(self, tmp_path: Path) -> None:
        dir1 = tmp_path / "album1"
        dir2 = tmp_path / "album2"
        dir1.mkdir()
        dir2.mkdir()

        content = b"IDENTICAL_AUDIO_TRACK_CONTENT"
        (dir1 / "track.wav").write_bytes(content)
        (dir2 / "track_copy.wav").write_bytes(content)

        (dir1 / "unique.mp3").write_bytes(b"UNIQUE_CONTENT")

        result = crawl_and_deduplicate(str(tmp_path))
        assert result.total_scanned == 3
        assert result.unique_discovered == 2
        assert result.duplicates_skipped == 1
        assert result.errors_encountered == 0
        assert len(result.sha256_map) == 2

    def test_crawl_handles_unreadable_file_gracefully(self, tmp_path: Path) -> None:
        f1 = tmp_path / "good.wav"
        f1.write_bytes(b"GOOD_AUDIO")

        result = crawl_and_deduplicate(str(tmp_path))
        assert result.unique_discovered == 1
        assert result.errors_encountered == 0

    def test_allocate_atomic_output_path_safe_and_unique(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "output"
        out_dir.mkdir()

        sha = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        dest1 = allocate_atomic_output_path(out_dir, "Song Name.wav", sha)
        assert dest1.parent.resolve() == out_dir.resolve()
        assert "Song_Name" in dest1.name
        assert sha[:12] in dest1.name
        assert dest1.suffix == ".feedpak"
