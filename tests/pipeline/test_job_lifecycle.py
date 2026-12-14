"""Unit tests for durable API job lifecycle and cooperative cancellation."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from src.models.job import JobState, JobStatus
from src.pipeline.job_runner import JobRunner
from src.pipeline.job_store import JobStore


class TestJobLifecycle:
    """Validate persistence, state transitions, and cancellation semantics."""

    def test_durable_job_persistence_across_restarts(self, tmp_path: Path) -> None:
        job_dir = tmp_path / "jobs"
        store1 = JobStore(job_dir)

        job = JobState(
            job_id="a" * 32,
            owner_id="user_1",
            source_name="guitar_track.wav",
            source_kind="audio",
            status=JobStatus.PROCESSING,
            stage="demucs_separation",
            progress=0.4,
        )
        store1.save(job)

        # Simulate process bounce with new JobStore instance
        store2 = JobStore(job_dir)
        reloaded = store2.get("a" * 32)
        assert reloaded is not None
        assert reloaded.job_id == "a" * 32
        assert reloaded.owner_id == "user_1"
        assert reloaded.status == JobStatus.PROCESSING
        assert reloaded.stage == "demucs_separation"
        assert reloaded.progress == 0.4

    @pytest.mark.asyncio
    async def test_cooperative_cancellation_terminates_task_promptly(self) -> None:
        runner = JobRunner()
        cancelled_flag = False
        cleanup_performed = False

        async def long_running_operation() -> None:
            nonlocal cancelled_flag, cleanup_performed
            try:
                while True:
                    await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                cancelled_flag = True
                cleanup_performed = True
                raise

        runner.submit("job_cancel_me", long_running_operation)
        assert runner.active_count() == 1

        # Give task a moment to start
        await asyncio.sleep(0.02)
        success = runner.cancel("job_cancel_me")
        assert success is True

        # Wait for task callback cleanup
        await asyncio.sleep(0.02)
        assert runner.active_count() == 0
        assert cancelled_flag is True
        assert cleanup_performed is True

    def test_terminal_states_persist_error_context(self, tmp_path: Path) -> None:
        job_dir = tmp_path / "jobs"
        store = JobStore(job_dir)

        # Failed state with error message
        failed_job = JobState(
            job_id="f" * 32,
            owner_id="user_1",
            source_name="corrupt.wav",
            source_kind="audio",
            status=JobStatus.FAILED,
            stage="audio_preparation",
            error="CRC32 header validation failed",
            progress=0.1,
        )
        store.save(failed_job)

        reloaded_failed = store.get("f" * 32)
        assert reloaded_failed is not None
        assert reloaded_failed.status == JobStatus.FAILED
        assert reloaded_failed.error == "CRC32 header validation failed"

        # Completed state with artifact path
        completed_job = JobState(
            job_id="c" * 32,
            owner_id="user_1",
            source_name="song.wav",
            source_kind="audio",
            status=JobStatus.COMPLETED,
            stage="completed",
            artifact_path="data/output/completed_job_1.feedpak",
            progress=1.0,
        )
        store.save(completed_job)

        reloaded_completed = store.get("c" * 32)
        assert reloaded_completed is not None
        assert reloaded_completed.status == JobStatus.COMPLETED
        assert reloaded_completed.artifact_path == "data/output/completed_job_1.feedpak"
