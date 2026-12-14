"""Exercise durable API admission holds without running user services."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, Response
import pytest

from src.api import server
from src.models.job import JobState, JobStatus
from src.orchestration.windows_command import CommandCleanupIncomplete
from src.pipeline.job_runner import JobRunner
from src.pipeline.job_store import JobStore
from src.pipeline.staging_cleaner import StagingCleaner


@pytest.fixture
def environment(tmp_path, monkeypatch):
    """Isolate storage and inject a pipeline cleanup failure."""
    store = JobStore(tmp_path / "jobs")
    monkeypatch.setattr(server, "job_store", store)
    monkeypatch.setattr(server, "job_runner", JobRunner())
    monkeypatch.setattr(server, "STAGING_ROOT", tmp_path / "staging")
    monkeypatch.setattr(server, "OUTPUT_ROOT", tmp_path / "output")
    monkeypatch.setattr(server, "_resolve_crnn_checkpoint", lambda: "fixture")
    monkeypatch.setattr(server, "require_crnn_checkpoint", lambda *a, **kw: "fixture")
    job = JobState(
        job_id="c" * 32,
        owner_id="fixture",
        source_name="input.wav",
        source_kind="audio",
    )
    store.save(job)
    stage = server.STAGING_ROOT / job.job_id
    stage.mkdir(parents=True)
    (stage / "input.wav").write_bytes(b"owned input")
    return job, stage


class TestCleanupHold:
    """Retain job inputs and deny new work until cleanup is reconciled."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("wrapped", [False, True])
    async def test_failure_persists_hold_across_store_reload(
        self, environment, monkeypatch, wrapped
    ):
        job, stage = environment

        async def fail(*args, **kwargs):
            try:
                error = CommandCleanupIncomplete("native owner unresolved")
                error.add_note("retained fixture staging")
                raise error
            except CommandCleanupIncomplete as error:
                if wrapped:
                    raise RuntimeError("export failed") from error
                raise

        monkeypatch.setattr(server, "process_single_audio_file", fail)
        await server._execute_job(job.job_id, str(stage / "input.wav"), "audio")
        monkeypatch.setattr(server, "job_store", JobStore(server.job_store.root))
        state = server.job_store.get(job.job_id)
        assert state.status == JobStatus.FAILED
        assert state.cleanup_required and state.stage == "cleanup_required"
        assert (stage / "input.wav").read_bytes() == b"owned input"
        with pytest.raises(HTTPException) as result:
            server._check_admission("another-owner")
        assert result.value.status_code == 503
        response = Response()
        readiness = await server.readyz(response)
        assert response.status_code == 503
        assert readiness["cleanup_required"] is True
        assert readiness["capacity_ready"] is False
        cleaner = StagingCleaner(
            server.STAGING_ROOT, 0, protected=server._staging_protected
        )
        assert cleaner.prune(datetime.now(timezone.utc) + timedelta(days=100)) == []
        assert stage.exists()

    @pytest.mark.asyncio
    async def test_ordinary_failure_releases_staging(self, environment, monkeypatch):
        job, stage = environment

        async def fail(*args, **kwargs):
            raise ValueError("ordinary failure")

        monkeypatch.setattr(server, "process_single_audio_file", fail)
        await server._execute_job(job.job_id, str(stage / "input.wav"), "audio")
        assert not server.job_store.get(job.job_id).cleanup_required
        assert not stage.exists()
        server._check_admission("fixture-ordinary")

    def test_active_job_staging_is_not_age_pruned(self, environment):
        job, stage = environment
        cleaner = StagingCleaner(
            server.STAGING_ROOT, 0, protected=server._staging_protected
        )
        assert cleaner.prune(datetime.now(timezone.utc) + timedelta(days=100)) == []
        assert stage.exists()
