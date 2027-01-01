"""Exercise durable API admission holds without running user services."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from pathlib import Path
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, Response
import pytest

from src.api import server
from src.models.job import JobState, JobStatus
from src.orchestration.windows_command import CommandCleanupIncomplete
from src.pipeline.job_runner import JobRunner
from src.pipeline.job_retention import quarantine_receipt
from src.pipeline.job_store import JobStore, settled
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
    async def test_quarantine_holds_admission_and_staging(
        self, environment, monkeypatch
    ):
        job, stage = environment
        root = server.job_store.root
        path = root / f"{job.job_id}.json"
        original = path.read_bytes()
        path.write_bytes(b"{")
        quarantine_receipt(server.job_store, path.name, apply=True)
        monkeypatch.setattr(server, "job_store", JobStore(root))
        response = Response()
        assert (await server.readyz(response))["cleanup_required"] is True
        assert response.status_code == 503
        with pytest.raises(HTTPException) as result:
            server._check_admission("another-owner")
        assert result.value.status_code == 503
        assert server._staging_protected(stage)
        quarantine_receipt(server.job_store, path.name, undo=True, apply=True)
        assert server._cleanup_hold()
        path.write_bytes(original)
        assert not server._cleanup_hold()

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


def _remote_cancel(job: JobState) -> JobState:
    remote = JobStore(server.job_store.root)
    state = remote.get(job.job_id)
    assert state and state.status == JobStatus.PROCESSING
    state.status = JobStatus.CANCELLED
    state.stage = "cancelled"
    return remote.save(state)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["none", "native", "removal"])
async def test_remote_cancellation_retains_inputs_until_drain(
    environment: tuple[JobState, Path], monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    from src.orchestration.native_work import run_native_work

    job, stage = environment
    started = threading.Event()
    finish = threading.Event()
    draining = asyncio.Event()

    def native() -> None:
        started.set()
        assert finish.wait(10)
        if failure == "native":
            raise CommandCleanupIncomplete("test failed to confirm native exit")

    async def process(*args: object, **kwargs: object) -> None:
        runner = asyncio.create_task(run_native_work(native))
        try:
            await asyncio.shield(runner)
        except asyncio.CancelledError:
            draining.set()
            runner.cancel()
            await runner
            raise

    monkeypatch.setattr(server, "process_single_audio_file", process)
    task = asyncio.create_task(
        server._execute_job(job.job_id, str(stage / "input.wav"), "audio")
    )
    try:
        assert await asyncio.to_thread(started.wait, 5)
        cancelled = _remote_cancel(job)
        assert cancelled.cancellation_pending and not settled(cancelled)
        await asyncio.wait_for(draining.wait(), 5)
        assert not task.done()
        assert server._staging_protected(stage)
        cleaner = StagingCleaner(
            server.STAGING_ROOT, 0, protected=server._staging_protected
        )
        assert cleaner.prune(datetime.now(timezone.utc) + timedelta(days=10)) == []
        assert stage.exists()
        if failure == "removal":

            def deny(path: Path) -> None:
                assert path == stage
                raise PermissionError("locked")

            monkeypatch.setattr(server.shutil, "rmtree", deny)
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        finish.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    final = JobStore(server.job_store.root).get(job.job_id)
    assert final and final.status == JobStatus.CANCELLED
    assert not final.artifact_path
    if failure == "none":
        assert not stage.exists() and settled(final)
        assert not final.cancellation_pending
        server.job_store.save(cancelled)
        assert not server.job_store.get(job.job_id).cancellation_pending
    else:
        assert final.cleanup_required and final.cleanup_notes
        assert server._cleanup_hold() and not settled(final)
        assert (stage / "input.wav").read_bytes() == b"owned input"


def test_unacknowledged_cancel_holds_after_worker_exit(
    environment: tuple[JobState, Path],
) -> None:
    job, stage = environment
    with server.job_store.attempt(job.job_id) as worker:
        assert worker
        _remote_cancel(job)
        assert not server._cleanup_hold()
    assert server._cleanup_hold()
    assert server._staging_protected(stage)


@pytest.mark.skipif(os.name != "nt", reason="Windows process ownership")
@pytest.mark.asyncio
async def test_other_server_cancels_specialist_descendant(
    environment: tuple[JobState, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import _winapi
    from src.orchestration.windows_command import run_owned_command_async

    job, stage = environment
    job.workflow = "specialist"
    server.job_store.save(job)
    marker = stage / "child.pid"
    child = (
        "import os,time,pathlib; "
        f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(30)"
    )
    parent = (
        "import subprocess,sys,time; "
        f"subprocess.Popen([sys._base_executable,'-c',{child!r}]); time.sleep(30)"
    )

    async def process(*args: object, **kwargs: object) -> None:
        await run_owned_command_async(
            [sys._base_executable, "-c", parent], timeout_seconds=15
        )
        pytest.fail("Unexpected specialist completion")

    monkeypatch.setattr(server, "process_specialist_source", process)
    task = asyncio.create_task(
        server._execute_job(job.job_id, str(stage / "input.wav"), "audio")
    )
    handle = None
    try:
        async with asyncio.timeout(8):
            while not marker.exists() or not marker.read_text().isdigit():
                assert not task.done()
                await asyncio.sleep(0.02)
        handle = _winapi.OpenProcess(0x100000, False, int(marker.read_text()))
        assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
        _remote_cancel(job)
        async with asyncio.timeout(5):
            with pytest.raises(asyncio.CancelledError):
                await asyncio.shield(task)
        assert _winapi.WaitForSingleObject(handle, 0) == 0
        assert not stage.exists()
        final = server.job_store.get(job.job_id)
        assert final and final.status == JobStatus.CANCELLED and settled(final)
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if handle is not None:
            _winapi.CloseHandle(handle)
