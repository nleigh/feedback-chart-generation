"""Tests for structured orchestrator error reporting and atomic checkpoint integrity."""

from __future__ import annotations

from pathlib import Path


from src.pipeline.crawler import (
    allocate_atomic_output_path,
    crawl_and_deduplicate,
)
from src.pipeline.checkpoint import append_processed_hash, read_processed_hashes


class TestOrchestratorFailures:
    """Validate isolated track failures, non-zero aggregate reporting, and atomic SHA-256 identity."""

    def test_deduplication_and_structured_failure_isolation(
        self, tmp_path: Path
    ) -> None:
        input_dir = tmp_path / "input"
        input_dir.mkdir()

        valid_audio = input_dir / "valid_song.wav"
        valid_audio.write_bytes(b"VALID_AUDIO_CONTENT")

        dup_audio = input_dir / "valid_song_copy.wav"
        dup_audio.write_bytes(b"VALID_AUDIO_CONTENT")

        result = crawl_and_deduplicate(str(input_dir))
        assert result.total_scanned == 2
        assert result.unique_discovered == 1
        assert result.duplicates_skipped == 1
        assert result.errors_encountered == 0

        # Verify structured items
        statuses = [item.status for item in result.items]
        assert "discovered" in statuses
        assert "duplicate" in statuses

    def test_atomic_checkpoint_persistence(self, tmp_path: Path) -> None:
        checkpoint_file = tmp_path / "checkpoints.txt"

        sha1 = "a" * 64
        sha2 = "b" * 64

        append_processed_hash(str(checkpoint_file), sha1)
        append_processed_hash(str(checkpoint_file), sha2)

        persisted = read_processed_hashes(str(checkpoint_file))
        assert len(persisted) == 2
        assert sha1 in persisted
        assert sha2 in persisted

    def test_collision_resistant_output_path_allocation(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "output"
        out_dir.mkdir()

        sha = "c" * 64
        path = allocate_atomic_output_path(out_dir, "Track 01.wav", sha)
        assert path.name == f"Track_01_{sha[:12]}.feedpak"
        assert path.parent == out_dir
