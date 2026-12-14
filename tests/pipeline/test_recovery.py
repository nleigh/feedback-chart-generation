from __future__ import annotations

from pathlib import Path

from src.orchestration.dlq_handler import DeadLetterQueue
from src.pipeline.recovery import AutoHealingRecoveryManager


class TestAutoHealingRecoveryManager:
    """Test suite for AutoHealingRecoveryManager."""

    def test_execute_success(self, tmp_path: Path) -> None:
        """Verify successful function execution without quarantine."""
        dlq = DeadLetterQueue(quarantine_dir=tmp_path / "dlq")
        manager = AutoHealingRecoveryManager(dlq_handler=dlq, max_retries=2)
        test_file = tmp_path / "file.wav"
        test_file.touch()

        def process(path: Path) -> dict[str, str]:
            return {"status": "ok"}

        res = manager.execute_with_auto_healing(test_file, process)
        assert res["status"] == "success"
        assert res["attempts"] == 1

    def test_execute_quarantine_on_failure(self, tmp_path: Path) -> None:
        """Verify quarantine movement after retries exhaust."""
        dlq_dir = tmp_path / "dlq"
        dlq = DeadLetterQueue(quarantine_dir=dlq_dir)
        manager = AutoHealingRecoveryManager(dlq_handler=dlq, max_retries=2)
        bad_file = tmp_path / "failing.wav"
        bad_file.write_text("bad data")

        def failing_process(path: Path) -> dict[str, str]:
            raise RuntimeError("Permanent failure")

        res = manager.execute_with_auto_healing(bad_file, failing_process)
        assert res["status"] == "quarantined"
        assert res["attempts"] == 2
        assert (dlq_dir / "failing.wav").exists()
