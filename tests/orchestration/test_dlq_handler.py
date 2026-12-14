from __future__ import annotations

from pathlib import Path

from src.orchestration.dlq_handler import DeadLetterQueue


class TestDeadLetterQueue:
    """Test suite for DeadLetterQueue class."""

    def test_quarantine_failed_job(self, tmp_path: Path) -> None:
        """Verify file movement and log generation when job fails."""
        dlq_dir = tmp_path / "dead_letter"
        dlq = DeadLetterQueue(quarantine_dir=dlq_dir)

        bad_file = tmp_path / "corrupt_archive.wav"
        bad_file.write_text("corrupted content")

        record = dlq.quarantine_failed_job(
            file_path=bad_file,
            error=ValueError("Corrupted header"),
            job_metadata={"song_id": 123},
        )

        assert record["error_message"] == "Corrupted header"
        assert not bad_file.exists()
        assert (dlq_dir / "corrupt_archive.wav").exists()
        assert (dlq_dir / "corrupt_archive_error.json").exists()

    def test_list_and_redrive_jobs(self, tmp_path: Path) -> None:
        """Verify listing quarantined jobs and re-driving files."""
        dlq_dir = tmp_path / "dlq"
        redrive_dir = tmp_path / "retry_dir"
        dlq = DeadLetterQueue(quarantine_dir=dlq_dir)

        bad_file = tmp_path / "bad.wav"
        bad_file.write_text("bad data")
        dlq.quarantine_failed_job(file_path=bad_file, error="Read error")

        jobs = dlq.list_quarantined_jobs()
        assert len(jobs) == 1

        count = dlq.redrive_failed_jobs(target_dest_dir=redrive_dir)
        assert count == 1
        assert (redrive_dir / "bad.wav").exists()
        assert len(dlq.list_quarantined_jobs()) == 0

    def test_redrive_jobs_repeated_collision_renaming(self, tmp_path: Path) -> None:
        """Verify redrive produces unique counter suffixes when target filenames collide."""
        dlq_dir = tmp_path / "dlq"
        redrive_dir = tmp_path / "retry_dir"
        redrive_dir.mkdir(parents=True, exist_ok=True)
        dlq = DeadLetterQueue(quarantine_dir=dlq_dir)

        # Pre-create colliding files in redrive_dir
        (redrive_dir / "bad.wav").write_text("existing file")
        (redrive_dir / "bad_redrive1.wav").write_text("existing redrive 1")

        bad_file = tmp_path / "bad.wav"
        bad_file.write_text("new bad data")
        dlq.quarantine_failed_job(file_path=bad_file, error="Read error")

        count = dlq.redrive_failed_jobs(target_dest_dir=redrive_dir)
        assert count == 1
        assert (redrive_dir / "bad_redrive2.wav").exists()
