"""Test local admission readiness through HTTP and filesystem boundaries."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import AsyncClient, ASGITransport

from src.api import readiness, server
from src.orchestration.vram_manager import get_vram_manager
from src.pipeline.job_runner import JobRunner
from src.pipeline.staging_cleaner import StagingCleaner


@pytest.fixture
def environment(tmp_path, monkeypatch):
    """Use isolated storage, a real runner and a controlled checkpoint probe."""
    monkeypatch.setenv("PIPELINE_ENV", "development")
    monkeypatch.setenv("API_DEPLOYMENT_MODE", "local")
    monkeypatch.setenv("API_AUTH_REQUIRED", "false")
    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.delenv("API_TOKENS", raising=False)
    staging, output, jobs = (tmp_path / name for name in ("staging", "output", "jobs"))
    for root in (staging, output, jobs):
        root.mkdir()
    monkeypatch.setattr(server, "STAGING_ROOT", staging)
    monkeypatch.setattr(server, "OUTPUT_ROOT", output)
    monkeypatch.setattr(
        server, "job_store", SimpleNamespace(root=jobs, list=lambda: [])
    )
    monkeypatch.setattr(server, "job_runner", JobRunner())
    monkeypatch.setattr(server, "staging_cleaner", StagingCleaner(staging, 24))
    monkeypatch.setattr(server, "cleaner_task", None)
    monkeypatch.setattr(server, "MAX_ACTIVE_JOBS", 1)

    def qualified(path, *, require_qualified):
        assert require_qualified is True
        return "qualified-fixture.pt"

    monkeypatch.setattr(server, "require_crnn_checkpoint", qualified)
    monkeypatch.setattr(server, "specialist_resources_ready", lambda: True)
    return staging, output, jobs


class TestReadiness:
    """Check readiness without loading models or starting a native server."""

    @pytest.mark.asyncio
    async def test_lifespan_controls_readiness(self, environment):
        async with AsyncClient(
            transport=ASGITransport(app=server.app, client=("127.0.0.1", 50000)),
            base_url="http://localhost",
        ) as client:
            assert (await client.get("/readyz")).status_code == 503
            async with server.lifespan(server.app):
                response = await client.get("/readyz")
                assert response.status_code == 200
                data = response.json()
                assert data["status"] == "ready"
                assert data["checkpoint_ready"] is True
                assert data["runtime_ready"] is True
                assert data["capacity_ready"] is True
                assert data["storage_ready"] == {
                    "staging": True,
                    "output": True,
                    "jobs": True,
                }
            assert (await client.get("/readyz")).status_code == 503
            assert (await client.get("/health")).status_code == 200
        for root in environment:
            assert list(root.iterdir()) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure",
        ["missing_specialist", "capacity", "runtime", "storage"],
    )
    async def test_failed_dependency_returns_503(
        self, environment, monkeypatch, failure
    ):
        async with server.lifespan(server.app):
            if failure == "missing_specialist":
                monkeypatch.setattr(server, "specialist_resources_ready", lambda: False)
            elif failure == "capacity":
                server.job_runner.submit("held", asyncio.Event().wait)
            elif failure == "runtime":
                server.cleaner_task.cancel()
                await asyncio.gather(server.cleaner_task, return_exceptions=True)
            elif failure == "storage":
                environment[2].rmdir()
            async with AsyncClient(
                transport=ASGITransport(app=server.app, client=("127.0.0.1", 50000)),
                base_url="http://localhost",
            ) as client:
                response = await client.get("/readyz")
                assert response.status_code == 503
                assert response.json()["status"] == "degraded"
                assert (await client.get("/healthz")).json() == {"status": "ok"}
                if failure == "capacity":
                    assert response.json()["active_jobs"] == 1
                    assert response.json()["capacity_ready"] is False
                if failure == "storage":
                    assert response.json()["storage_ready"]["jobs"] is False
                    assert not environment[2].exists()

    @pytest.mark.asyncio
    async def test_exceptional_lifespan_stops_runtime(self, environment):
        with pytest.raises(ValueError, match="request failure"):
            async with server.lifespan(server.app):
                server.job_runner.submit("held", asyncio.Event().wait)
                raise ValueError("request failure")
        assert server.cleaner_task is None
        assert server.job_runner.active_count() == 0

    def test_vram_manager_readiness_probe(self):
        report = get_vram_manager().check_readiness()
        assert report["status"] == "ready"
        assert report["active_leases"] == 0
        assert "cooperating processes" in report["coordination_scope"]


class TestStorageReadiness:
    """Probe actual isolated storage and injected I/O failures."""

    def test_round_trip_preserves_existing_files(self, tmp_path):
        existing = tmp_path / "job.json"
        existing.write_bytes(b"keep this state")
        assert readiness.storage_ready(tmp_path) is True
        assert existing.read_bytes() == b"keep this state"
        assert list(tmp_path.iterdir()) == [existing]

    def test_missing_root_is_not_created(self, tmp_path):
        missing = tmp_path / "missing"
        assert readiness.storage_ready(missing) is False
        assert not missing.exists()

    @pytest.mark.parametrize("operation", ["fsync", "replace"])
    def test_failed_durability_operation_is_not_ready(
        self, tmp_path, monkeypatch, operation
    ):
        def fail(*args):
            raise OSError("storage failure")

        monkeypatch.setattr(readiness.os, operation, fail)
        assert readiness.storage_ready(tmp_path) is False
        assert list(tmp_path.iterdir()) == []

    def test_corrupt_read_is_not_ready(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Path, "read_bytes", lambda _: b"corrupt")
        assert readiness.storage_ready(tmp_path) is False
        assert list(tmp_path.iterdir()) == []
