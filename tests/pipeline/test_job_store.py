from __future__ import annotations

import multiprocessing
import os
from pathlib import Path

import pytest

from src.models.job import JobState, JobStatus
from src.pipeline.job_store import JobStore, StaleAttempt


class TestJobStore:
    """Tests for durable job persistence."""

    def test_round_trip_and_update(self, tmp_path: Path) -> None:
        store = JobStore(tmp_path)
        state = JobState(
            job_id="a" * 32,
            owner_id="owner",
            source_name="song.wav",
            source_kind="audio",
        )

        store.save(state)
        state.status = JobStatus.COMPLETED
        store.save(state)

        restored = store.get(state.job_id)
        assert restored is not None
        assert restored.status is JobStatus.COMPLETED
        assert not list(tmp_path.glob("*.tmp"))

    def test_rejects_invalid_job_id(self, tmp_path: Path) -> None:
        store = JobStore(tmp_path)
        with pytest.raises(ValueError, match="Invalid job ID"):
            store.get("../outside")


def _crash_worker(root: Path, job_id: str) -> None:
    with JobStore(root).attempt(job_id) as claimed:
        assert claimed is not None
        os._exit(73)


def test_abrupt_exit_releases_worker_but_invalidates_old_writes(tmp_path: Path) -> None:
    first = JobStore(tmp_path)
    second = JobStore(tmp_path)
    state = first.save(
        JobState(
            job_id="b" * 32,
            owner_id="owner",
            source_name="song",
            source_kind="audio",
            workflow="specialist",
        )
    )
    process = multiprocessing.get_context("spawn").Process(
        target=_crash_worker, args=(tmp_path, state.job_id)
    )
    process.start()
    process.join(20)
    if process.is_alive():
        process.terminate()
        process.join()
    assert process.exitcode == 73
    old = first.get(state.job_id)
    assert old and old.attempt_id
    with second.attempt(state.job_id, expected=old, recovery=True) as replacement:
        assert replacement and replacement.attempt_id != old.attempt_id
        with first.attempt(
            state.job_id, expected=replacement, recovery=True
        ) as duplicate:
            assert duplicate is None
        old.status = JobStatus.COMPLETED
        old.artifact_path = "stale.feedpak"
        with pytest.raises(StaleAttempt):
            first.save(old)
        with pytest.raises(StaleAttempt):
            first.save(state)
        assert first.get(state.job_id) == replacement
    with first.attempt(state.job_id, expected=old, recovery=True) as stale:
        assert stale is None


def test_claim_binds_owner_plan_and_terminal_result(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    other = JobStore(tmp_path)
    pending = store.save(
        JobState(
            job_id="c" * 32, owner_id="owner", source_name="song", source_kind="audio"
        )
    )
    wrong = pending.model_copy(update={"owner_id": "other"})
    with store.attempt(pending.job_id, expected=wrong) as mismatched:
        assert mismatched is None
    with store.attempt(pending.job_id, expected=pending) as worker:
        assert worker and worker.attempt_id
        for field, value in (
            ("owner_id", "other"),
            ("separator", "none"),
            ("qa_mode", "local"),
            ("request_sha256", "b" * 64),
        ):
            with pytest.raises(StaleAttempt):
                other.save(worker.model_copy(update={field: value}))
        cancelled = other.save(
            worker.model_copy(update={"status": JobStatus.CANCELLED})
        )
        with pytest.raises(StaleAttempt):
            store.save(worker)
        worker.status = JobStatus.COMPLETED
        worker.artifact_path = "late.feedpak"
        with pytest.raises(StaleAttempt):
            store.save(worker)
        assert store.get(worker.job_id) == cancelled
    with other.attempt(pending.job_id, expected=cancelled, recovery=True) as terminal:
        assert terminal is None
