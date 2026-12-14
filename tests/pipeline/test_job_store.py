from __future__ import annotations

from pathlib import Path

import pytest

from src.models.job import JobState, JobStatus
from src.pipeline.job_store import JobStore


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
