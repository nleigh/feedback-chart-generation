"""Integration tests for the full FastAPI server lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import Generator
import io
import json
import os
from pathlib import Path
import time
from typing import Any
from unittest.mock import AsyncMock, patch
import zipfile

from fastapi.testclient import TestClient
from fastapi import WebSocketDisconnect
import pytest

from src.api import server
from src.utils.hashing import file_sha256
from src.utils.demo import write_demo
from src.models.job import JobState, JobStatus
from src.pipeline.job_runner import JobRunner
from src.pipeline.job_store import JobStore
from src.pipeline.staging_cleaner import StagingCleaner


def _client() -> TestClient:
    """Use an explicit loopback peer and permitted browser origin."""
    return TestClient(
        server.app,
        base_url="http://localhost",
        client=("127.0.0.1", 50000),
        headers={"Origin": "http://localhost:5173"},
    )


class TestSocketTerminalLifecycle:
    """Verify both route families close on actual pipeline terminal events."""

    @pytest.mark.parametrize(
        "status,event",
        [
            (JobStatus.COMPLETED, "pipeline_complete"),
            (JobStatus.FAILED, "pipeline_error"),
            (JobStatus.CANCELLED, "pipeline_cancelled"),
        ],
    )
    def test_terminal_delivery_releases_both_hubs(
        self, test_environment: dict[str, Any], status: JobStatus, event: str
    ) -> None:
        state = JobState(
            job_id="a" * 32, owner_id="alice", source_name="test", source_kind="audio"
        )
        server.job_store.save(state)
        headers = {"Authorization": "Bearer token-alice"}
        with _client() as client:
            with client.websocket_connect(
                f"ws://localhost/ws/jobs/{state.job_id}", headers=headers
            ) as progress:
                with client.websocket_connect(
                    f"ws://localhost/ws/bridge?job_id={state.job_id}", headers=headers
                ) as bridge:
                    assert progress.receive_json()["type"] == "snapshot"
                    state.status = status
                    server.job_store.save(state)
                    client.portal.call(server.emit_progress, state.job_id, event, {})
                    assert progress.receive_json()["type"] == event
                    assert bridge.receive_json()["type"] == event
                    for socket in (progress, bridge):
                        with pytest.raises(WebSocketDisconnect) as error:
                            socket.receive_json()
                        assert error.value.code == 1000
            assert not server.job_socket_hub.active_connections
            assert not server.bridge_server.active_connections

    @pytest.mark.parametrize(
        "status", [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]
    )
    def test_terminal_job_snapshot_closes_immediately(
        self, test_environment: dict[str, Any], status: JobStatus
    ) -> None:
        state = JobState(
            job_id="c" * 32,
            owner_id="alice",
            source_name="test",
            source_kind="audio",
            status=status,
        )
        server.job_store.save(state)
        with _client() as client:
            with client.websocket_connect(
                f"ws://localhost/ws/jobs/{state.job_id}",
                headers={"Authorization": "Bearer token-alice"},
            ) as socket:
                assert socket.receive_json()["data"]["status"] == status
                with pytest.raises(WebSocketDisconnect):
                    socket.receive_json()
            with client.websocket_connect(
                f"ws://localhost/ws/bridge?job_id={state.job_id}",
                headers={"Authorization": "Bearer token-alice"},
            ) as socket:
                assert socket.receive_json()["type"] == status.lower()
                with pytest.raises(WebSocketDisconnect):
                    socket.receive_json()
            assert not server.job_socket_hub.active_connections
            assert not server.bridge_server.active_connections


@pytest.fixture
def test_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[dict[str, Any], None, None]:
    """Configure an isolated runtime environment for server integration tests."""
    data_root = tmp_path / "pipeline_data"
    staging_root = data_root / "staging"
    output_root = data_root / "output"
    jobs_root = output_root / "jobs"

    staging_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    jobs_root.mkdir(parents=True, exist_ok=True)

    checkpoint = data_root / "mocked-inference.pt"
    checkpoint.write_bytes(b"file admission only; pipeline is mocked")
    monkeypatch.setattr(server, "CRNN_CHECKPOINT_PATH", str(checkpoint))
    monkeypatch.setattr(
        server,
        "require_crnn_checkpoint",
        lambda path, **kwargs: path if path and Path(path).is_file() else None,
    )

    store = JobStore(jobs_root)
    runner = JobRunner()

    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.setenv("API_DEPLOYMENT_MODE", "local")
    monkeypatch.setenv("PIPELINE_ENV", "development")
    tokens = {"token-alice": "alice", "token-bob": "bob"}
    monkeypatch.setenv("API_TOKENS", json.dumps(tokens))
    monkeypatch.setenv("API_AUTH_REQUIRED", "true")
    monkeypatch.setenv("PIPELINE_DATA_ROOT", str(data_root))
    monkeypatch.setenv("MAX_UPLOAD_MB", "5")
    monkeypatch.setenv("MAX_ACTIVE_JOBS", "5")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "20")
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")

    monkeypatch.setattr(server, "DATA_ROOT", data_root)
    monkeypatch.setattr(server, "STAGING_ROOT", staging_root)
    monkeypatch.setattr(server, "OUTPUT_ROOT", output_root)
    monkeypatch.setattr(server, "JOB_ROOT", jobs_root)
    monkeypatch.setattr(server, "job_store", store)
    monkeypatch.setattr(server, "job_runner", runner)
    monkeypatch.setattr(
        server, "staging_cleaner", StagingCleaner(staging_root, retention_hours=24.0)
    )
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 5 * 1024 * 1024)
    monkeypatch.setattr(server, "MAX_ACTIVE_JOBS", 5)
    monkeypatch.setattr(server, "RATE_LIMIT_PER_MINUTE", 20)
    monkeypatch.setattr(server, "specialist_resources_ready", lambda: True)

    async def default_fake_process(source: str, output_dir: str, **kwargs: Any) -> str:
        feedpak = Path(output_dir) / "output.feedpak"
        _create_mock_feedpak(feedpak)
        return str(feedpak)

    monkeypatch.setattr(server, "process_single_audio_file", default_fake_process)

    async def default_specialist(
        source: str, source_kind: str, output_dir: Path, **kwargs: Any
    ) -> dict[str, Any]:
        return {
            "feedpak": await default_fake_process(source, str(output_dir), **kwargs),
            "qa_completion": {"completed": False, "status": "skipped"},
        }

    monkeypatch.setattr(server, "process_specialist_source", default_specialist)
    server.submission_times.clear()
    server.subscribers.clear()

    yield {
        "data_root": data_root,
        "staging_root": staging_root,
        "output_root": output_root,
        "jobs_root": jobs_root,
        "job_store": store,
        "job_runner": runner,
        "tokens": tokens,
    }

    asyncio.run(runner.shutdown())


def _create_mock_feedpak(destination: Path) -> Path:
    """Create a valid mock feedpak archive for testing."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w") as archive:
        archive.writestr("manifest.yaml", "title: Test Song\nartist: Test Artist\n")
        archive.writestr("arrangements/lead.json", "[]")
    return destination


async def _wait_for_job_status(
    job_id: str,
    target_status: JobStatus,
    timeout: float = 5.0,
) -> JobState:
    """Poll job store until job reaches expected status or timeout is exceeded."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = server.job_store.get(job_id)
        if state and state.status == target_status:
            return state
        await asyncio.sleep(0.001)
    state = server.job_store.get(job_id)
    if state and state.status == target_status:
        return state
    raise TimeoutError(
        f"Job {job_id} did not reach {target_status} within {timeout}s "
        f"(current: {state.status if state else None})"
    )


class TestServerStartupAndProbes:
    """Tests for server startup, shutdown, health probes, readiness, and metrics."""

    def test_lifespan_initializes_directories_and_probes(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test that server startup lifespan creates runtime directories and exposes probes."""
        with _client() as client:
            assert test_environment["staging_root"].exists()
            assert test_environment["output_root"].exists()

            health_resp = client.get("/healthz")
            assert health_resp.status_code == 200
            assert health_resp.json() == {"status": "ok"}

            ready_resp = client.get("/readyz")
            assert ready_resp.status_code == 200
            ready_data = ready_resp.json()
            assert "status" in ready_data
            assert "active_jobs" in ready_data
            assert ready_data["max_active_jobs"] == 5

            assert client.get("/metrics").status_code == 401
            metrics_resp = client.get(
                "/metrics", headers={"Authorization": "Bearer token-alice"}
            )
            assert metrics_resp.status_code == 200
            assert "feedback_active_jobs" in metrics_resp.text
            assert "feedback_jobs_submitted_total" in metrics_resp.text

    def test_readyz_reports_checkpoint_readiness(
        self, test_environment: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Keep legacy checkpoint information separate from specialist readiness."""
        checkpoint_path = test_environment["data_root"] / "model.pt"
        checkpoint_path.write_bytes(b"checkpoint")
        monkeypatch.setattr(server, "CRNN_CHECKPOINT_PATH", str(checkpoint_path))

        with _client() as client:
            resp = client.get("/readyz")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ready"
            assert data["checkpoint_ready"] is True

        monkeypatch.setattr(server, "CRNN_CHECKPOINT_PATH", None)
        with _client() as client:
            resp = client.get("/readyz")
            assert resp.status_code == 200
            assert resp.json()["checkpoint_ready"] is False
            assert resp.json()["specialist_resources_ready"] is True
        monkeypatch.setattr(server, "specialist_resources_ready", lambda: False)
        with _client() as client:
            resp = client.get("/readyz")
            assert resp.status_code == 503
            assert resp.json()["status"] == "degraded"

    def test_cors_headers_and_preflight(self, test_environment: dict[str, Any]) -> None:
        """Test that CORS middleware handles preflight and allowed origins."""
        with _client() as client:
            preflight = client.options(
                "/api/jobs",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "Authorization",
                },
            )
            assert preflight.status_code == 200
            assert (
                preflight.headers.get("access-control-allow-origin")
                == "http://localhost:5173"
            )

            disallowed = client.options(
                "/api/jobs",
                headers={
                    "Origin": "http://unauthorized.domain.com",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert "access-control-allow-origin" not in disallowed.headers


class TestSubmissionAndAdmission:
    """Tests for file upload validation, URL processing, size limits, and admission controls."""

    def test_process_file_valid_extensions(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test that all supported audio extensions are accepted."""
        auth = {"Authorization": "Bearer token-alice"}
        extensions = [".wav", ".mp3", ".ogg", ".flac", ".m4a"]

        with _client() as client:
            for ext in extensions:
                filename = f"track{ext}"
                resp = client.post(
                    "/api/process",
                    files={
                        "file": (filename, b"test_payload", "application/octet-stream")
                    },
                    headers=auth,
                )
                assert resp.status_code == 202
                data = resp.json()
                assert data["status"] == "started"
                assert data["filename"] == filename
                assert len(data["job_id"]) == 32

    def test_process_file_validation_and_sanitization(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test valid formats, unsupported formats, empty filename, and path sanitization."""
        auth = {"Authorization": "Bearer token-alice"}

        with _client() as client:
            bad_ext = client.post(
                "/api/process",
                files={
                    "file": ("malicious.exe", b"binary", "application/octet-stream")
                },
                headers=auth,
            )
            assert bad_ext.status_code == 400
            assert "Unsupported file type" in bad_ext.json()["detail"]

            empty_name = client.post(
                "/api/process",
                files={"file": ("", b"binary", "application/octet-stream")},
                headers=auth,
            )
            assert empty_name.status_code in {400, 422}

            traversal = client.post(
                "/api/process",
                files={
                    "file": (
                        "../../traversal.wav",
                        b"content",
                        "application/octet-stream",
                    )
                },
                headers=auth,
            )
            assert traversal.status_code == 202
            job_id = traversal.json()["job_id"]
            state = server.job_store.get(job_id)
            assert state is not None
            assert state.source_name == "traversal.wav"
            assert Path(state.staged_path or "").name == "traversal.wav"

    def test_upload_size_limit_and_staging_cleanup(
        self, test_environment: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that uploads exceeding MAX_UPLOAD_BYTES are rejected and cleaned up."""
        monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 100)
        auth = {"Authorization": "Bearer token-alice"}

        with _client() as client:
            oversized_data = b"x" * 200
            resp = client.post(
                "/api/process",
                files={
                    "file": (
                        "large.wav",
                        io.BytesIO(oversized_data),
                        "application/octet-stream",
                    )
                },
                headers=auth,
            )
            assert resp.status_code == 413
            assert "Upload exceeds size limit" in resp.json()["detail"]

            for staged in test_environment["staging_root"].glob("**/*"):
                if staged.is_file():
                    assert staged.name != "large.wav"

    def test_rate_limiting_and_capacity_limits(
        self, test_environment: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that exceeding rate limits or active job capacity returns 429."""
        monkeypatch.setattr(server, "RATE_LIMIT_PER_MINUTE", 2)
        auth = {"Authorization": "Bearer token-alice"}

        with _client() as client:
            upload1 = ("song1.wav", b"riff", "audio/wav")
            upload2 = ("song2.wav", b"riff", "audio/wav")
            upload3 = ("song3.wav", b"riff", "audio/wav")

            r1 = client.post("/api/process", files={"file": upload1}, headers=auth)
            r2 = client.post("/api/process", files={"file": upload2}, headers=auth)
            r3 = client.post("/api/process", files={"file": upload3}, headers=auth)

            assert r1.status_code == 202
            assert r2.status_code == 202
            assert r3.status_code == 429
            assert "rate limit exceeded" in r3.json()["detail"].lower()

        monkeypatch.setattr(server, "MAX_ACTIVE_JOBS", 1)
        monkeypatch.setattr(server, "RATE_LIMIT_PER_MINUTE", 100)
        monkeypatch.setattr(test_environment["job_runner"], "active_count", lambda: 1)

        with _client() as client:
            r_cap = client.post(
                "/api/process",
                files={"file": ("song4.wav", b"riff", "audio/wav")},
                headers=auth,
            )
            assert r_cap.status_code == 429
            assert "capacity" in r_cap.json()["detail"].lower()


def test_indexed_history_status_and_updates(test_environment: dict[str, Any]) -> None:
    """Seek by owner and status across inserts, transitions and timestamp ties."""
    headers = {"Authorization": "Bearer token-alice"}
    store = server.job_store
    first = store.save(
        JobState(
            job_id="a" * 32, owner_id="alice", source_name="a", source_kind="audio"
        )
    )
    with _client() as client, patch.object(
        store, "_scan", side_effect=AssertionError("unexpected scan")
    ):
        second = store.save(first.model_copy(update={"job_id": "b" * 32}))
        store.save(first.model_copy(update={"job_id": "c" * 32, "owner_id": "bob"}))
        url = "/api/jobs?status=PENDING"

        def ids(query: str) -> list[str]:
            response = client.get(query, headers=headers)
            assert response.status_code == 200
            return [row["job_id"] for row in response.json()]

        assert ids(url + "&limit=1") == [second.job_id]
        assert ids(url + "&before=" + second.job_id) == [first.job_id]
        second.status = JobStatus.COMPLETED
        store.save(second)
        assert ids(url) == [first.job_id]
        assert ids("/api/jobs?status=COMPLETED") == [second.job_id]
        assert ids("/api/jobs?offset=1") == [first.job_id]
        first.owner_id = "bob"
        store.save(first)
        assert ids("/api/jobs") == [second.job_id]
        assert (
            client.get("/api/jobs?status=unknown", headers=headers).status_code == 422
        )


class TestConcurrentJobIsolation:
    """Tests for multi-tenant isolation, cross-owner rejection, and concurrent job execution."""

    def test_unauthenticated_requests_rejected_when_auth_required(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test that requests lacking valid bearer tokens return 401."""
        with _client() as client:
            resp = client.get("/api/jobs")
            assert resp.status_code == 401

            invalid_token_resp = client.get(
                "/api/jobs", headers={"Authorization": "Bearer invalid-token"}
            )
            assert invalid_token_resp.status_code == 401

    def test_tenant_job_isolation_and_cross_owner_rejection(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test that jobs created by Alice cannot be accessed, cancelled, or read by Bob."""
        alice_auth = {"Authorization": "Bearer token-alice"}
        bob_auth = {"Authorization": "Bearer token-bob"}

        with _client() as client:
            upload = ("test.wav", b"dummy audio content", "application/octet-stream")
            alice_submit = client.post(
                "/api/process", files={"file": upload}, headers=alice_auth
            )
            assert alice_submit.status_code == 202
            alice_job_id = alice_submit.json()["job_id"]

            alice_jobs = client.get("/api/jobs", headers=alice_auth).json()
            assert any(j["job_id"] == alice_job_id for j in alice_jobs)

            bob_jobs = client.get("/api/jobs", headers=bob_auth).json()
            assert not any(j["job_id"] == alice_job_id for j in bob_jobs)

            bob_get = client.get(f"/api/jobs/{alice_job_id}", headers=bob_auth)
            assert bob_get.status_code == 403
            assert bob_get.json()["detail"] == "Job belongs to another owner"

            bob_cancel = client.post(
                f"/api/jobs/{alice_job_id}/cancel", headers=bob_auth
            )
            assert bob_cancel.status_code == 403

            bob_artifact = client.get(
                f"/api/jobs/{alice_job_id}/artifact", headers=bob_auth
            )
            assert bob_artifact.status_code == 403

    @pytest.mark.asyncio
    async def test_concurrent_jobs_execute_with_isolated_resources(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test that concurrent submissions from different tenants execute in isolation."""
        alice_auth = {"Authorization": "Bearer token-alice"}
        bob_auth = {"Authorization": "Bearer token-bob"}

        async def fake_orchestrator(
            source: str, source_kind: str, output_dir: Path, **kwargs: Any
        ) -> dict[str, Any]:
            feedpak_path = Path(output_dir) / "output.feedpak"
            _create_mock_feedpak(feedpak_path)
            callback = kwargs.get("progress_callback")
            if callback:
                await callback("step_progress", {"progress": 0.5})
            await asyncio.sleep(0.001)
            return {
                "feedpak": str(feedpak_path),
                "qa_completion": {"completed": False, "status": "skipped"},
            }

        with patch(
            "src.api.server.process_specialist_source",
            new=AsyncMock(side_effect=fake_orchestrator),
        ):
            with _client() as client:
                alice_res = client.post(
                    "/api/process",
                    files={
                        "file": (
                            "alice_song.wav",
                            b"alice",
                            "application/octet-stream",
                        )
                    },
                    headers=alice_auth,
                )
                bob_res = client.post(
                    "/api/process",
                    files={
                        "file": ("bob_song.wav", b"bob", "application/octet-stream")
                    },
                    headers=bob_auth,
                )

                assert alice_res.status_code == 202
                assert bob_res.status_code == 202

                alice_id = alice_res.json()["job_id"]
                bob_id = bob_res.json()["job_id"]
                assert alice_id != bob_id

                alice_final = await _wait_for_job_status(alice_id, JobStatus.COMPLETED)
                bob_final = await _wait_for_job_status(bob_id, JobStatus.COMPLETED)

                assert alice_final.owner_id == "alice"
                assert bob_final.owner_id == "bob"

                assert alice_final.artifact_path is not None
                assert bob_final.artifact_path is not None
                assert alice_id in alice_final.artifact_path
                assert bob_id in bob_final.artifact_path
                assert alice_final.artifact_path != bob_final.artifact_path

                alice_dl = client.get(
                    f"/api/jobs/{alice_id}/artifact", headers=alice_auth
                )
                assert alice_dl.status_code == 200

                bob_dl = client.get(f"/api/jobs/{bob_id}/artifact", headers=bob_auth)
                assert bob_dl.status_code == 200


class TestProgressStreaming:
    """Tests for SSE and WebSocket progress streaming, event broadcasts, and state tracking."""

    @pytest.mark.asyncio
    async def test_sse_progress_streaming_lifecycle(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test SSE progress endpoint snapshot and live event broadcast."""
        test_job_id = "4" * 32
        state = JobState(
            job_id=test_job_id,
            owner_id="alice",
            source_name="sse_track.wav",
            source_kind="audio",
            status=JobStatus.PROCESSING,
            stage="queued",
            progress=0.0,
        )
        server.job_store.save(state)

        response = await server.progress_stream(test_job_id, "alice")
        assert response is not None
        gen = response.body_iterator

        first_event = await anext(gen)
        assert first_event["event"] == "snapshot"
        parsed_snapshot = json.loads(first_event["data"])
        assert parsed_snapshot["job_id"] == test_job_id

        await server.emit_progress(
            test_job_id, "demucs_step", {"progress": 0.5, "stage": "demucs"}
        )

        second_event = await anext(gen)
        assert second_event["event"] == "demucs_step"
        assert json.loads(second_event["data"]) == {
            "progress": 0.5,
            "stage": "demucs",
        }

        updated_state = server.job_store.get(test_job_id)
        assert updated_state is not None
        assert updated_state.progress == 0.5

        await gen.aclose()
        assert test_job_id not in server.subscribers

    def test_websocket_progress_streaming_lifecycle(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test WebSocket connection snapshot and event streaming."""
        test_job_id = "1" * 32
        state = JobState(
            job_id=test_job_id,
            owner_id="alice",
            source_name="guitar.wav",
            source_kind="audio",
            status=JobStatus.PROCESSING,
            stage="demucs_running",
            progress=0.45,
        )
        server.job_store.save(state)

        with _client() as client:
            with client.websocket_connect(
                f"ws://localhost/ws/jobs/{state.job_id}",
                headers={"Authorization": "Bearer token-alice"},
            ) as websocket:
                snapshot = websocket.receive_json()
                assert snapshot["type"] == "snapshot"
                assert snapshot["data"]["job_id"] == state.job_id
                assert snapshot["data"]["progress"] == 0.45

    def test_websocket_rejection_for_unauthorized_or_cross_tenant(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test WebSocket rejects unauthenticated or cross-owner requests."""
        test_job_id = "6" * 32
        state = JobState(
            job_id=test_job_id,
            owner_id="alice",
            source_name="secret.wav",
            source_kind="audio",
        )
        server.job_store.save(state)

        with _client() as client:
            with pytest.raises(Exception):
                with client.websocket_connect(
                    f"ws://localhost/ws/jobs/{state.job_id}",
                    headers={"Authorization": "Bearer token-bob"},
                ):
                    pass

            with pytest.raises(Exception):
                with client.websocket_connect(f"ws://localhost/ws/jobs/{state.job_id}"):
                    pass


class TestJobCancellationLifecycle:
    """Tests for job cancellation, task termination, idempotency, and resource cleanup."""

    @pytest.mark.asyncio
    async def test_job_cancellation_lifecycle(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test that cancelling an in-progress job halts execution and cleans resources."""
        auth = {"Authorization": "Bearer token-alice"}
        cancel_event = asyncio.Event()
        hang_forever = asyncio.Event()

        async def hanging_orchestrator(
            source: str, source_kind: str, output_dir: Path, **kwargs: Any
        ) -> dict[str, Any]:
            callback = kwargs.get("progress_callback")
            if callback:
                await callback("demucs_progress", {"progress": 0.1})
            cancel_event.set()
            await hang_forever.wait()
            raise AssertionError("Cancellation must interrupt the fixture")

        with patch(
            "src.api.server.process_specialist_source",
            new=AsyncMock(side_effect=hanging_orchestrator),
        ):
            with _client() as client:
                upload = (
                    "hang.wav",
                    b"hang_data",
                    "application/octet-stream",
                )
                res = client.post("/api/process", files={"file": upload}, headers=auth)
                assert res.status_code == 202
                job_id = res.json()["job_id"]

                await asyncio.wait_for(cancel_event.wait(), timeout=2.0)

                cancel_res = client.post(f"/api/jobs/{job_id}/cancel", headers=auth)
                assert cancel_res.status_code == 200
                assert cancel_res.json()["status"] == "CANCELLED"

                idempotent_cancel = client.post(
                    f"/api/jobs/{job_id}/cancel", headers=auth
                )
                assert idempotent_cancel.status_code == 200
                assert idempotent_cancel.json()["status"] == "CANCELLED"

                state = server.job_store.get(job_id)
                assert state is not None
                assert state.status == JobStatus.CANCELLED

    def test_idempotent_cancellation_on_terminal_jobs(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test that cancelling completed, failed, or cancelled jobs returns status idempotently."""
        auth = {"Authorization": "Bearer token-alice"}

        for status in [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]:
            job_id = os.urandom(16).hex()
            state = JobState(
                job_id=job_id,
                owner_id="alice",
                source_name="song.wav",
                source_kind="audio",
                status=status,
            )
            server.job_store.save(state)

            with _client() as client:
                resp = client.post(f"/api/jobs/{job_id}/cancel", headers=auth)
                assert resp.status_code == 200
                assert resp.json()["status"] == status.value


class TestRestartRecoveryAndPersistence:
    """Tests for job state persistence, recovery across server restarts, and staging pruning."""

    def test_restart_recovers_durable_jobs_and_artifacts(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test that restarting the API preserves terminal job states and artifact access."""
        job1_id = "a" * 32
        job2_id = "b" * 32
        feedpak_file = test_environment["output_root"] / job1_id / "song.feedpak"
        _create_mock_feedpak(feedpak_file)

        completed_job = JobState(
            job_id=job1_id,
            owner_id="alice",
            source_name="persisted_song.wav",
            source_kind="audio",
            status=JobStatus.COMPLETED,
            stage="completed",
            progress=1.0,
            artifact_path=str(feedpak_file),
        )
        test_environment["job_store"].save(completed_job)

        cancelled_job = JobState(
            job_id=job2_id,
            owner_id="alice",
            source_name="cancelled_song.wav",
            source_kind="audio",
            status=JobStatus.CANCELLED,
            stage="cancelled",
            progress=0.2,
        )
        test_environment["job_store"].save(cancelled_job)

        reloaded_store = JobStore(test_environment["jobs_root"])
        reloaded_runner = JobRunner()
        server.job_store = reloaded_store
        server.job_runner = reloaded_runner

        auth = {"Authorization": "Bearer token-alice"}
        with _client() as client:
            jobs_list = client.get("/api/jobs", headers=auth).json()
            assert len(jobs_list) >= 2
            ids = {j["job_id"] for j in jobs_list}
            assert job1_id in ids
            assert job2_id in ids

            j1_state = client.get(f"/api/jobs/{job1_id}", headers=auth).json()
            assert j1_state["status"] == "COMPLETED"
            assert j1_state["progress"] == 1.0

            j2_state = client.get(f"/api/jobs/{job2_id}", headers=auth).json()
            assert j2_state["status"] == "CANCELLED"

            download = client.get(f"/api/jobs/{job1_id}/artifact", headers=auth)
            assert download.status_code == 200
            assert download.headers["content-type"] == "application/zip"

    def test_restart_staging_cleaner_prunes_stale_files(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test that server startup lifespan triggers staging cleaner pruning."""
        stale_dir = test_environment["staging_root"] / "stale_job"
        stale_dir.mkdir(parents=True, exist_ok=True)
        stale_file = stale_dir / "old.wav"
        stale_file.write_bytes(b"old")

        old_time = time.time() - (48 * 3600)
        os.utime(stale_dir, (old_time, old_time))
        os.utime(stale_file, (old_time, old_time))

        server.staging_cleaner = StagingCleaner(
            test_environment["staging_root"], retention_hours=24.0
        )
        with _client():
            assert not stale_file.exists()

    @pytest.mark.parametrize("changed", [None, "package", "gp5", "musicxml", "report"])
    def test_recover_only_matching_score_set(
        self, test_environment: dict[str, Any], changed: str | None
    ) -> None:
        """Reattach a finished export without running specialist inference twice."""
        job_id = "d" * 32
        output = server.OUTPUT_ROOT / job_id
        _, package = write_demo(output)
        scores = {
            "gp5": package.with_suffix(".gp5"),
            "musicxml": output / "specialist" / "lead_tab.musicxml",
        }
        reports = {}
        for kind, path in scores.items():
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(kind.encode())
            reports[kind] = {f"{kind}_sha256": file_sha256(path), "losses": ["slide"]}
        job = server.job_store.save(
            JobState(
                job_id=job_id,
                owner_id="alice",
                workflow="specialist",
                source_name="demo.wav",
                source_kind="audio",
            )
        )
        with server.job_store.attempt(job_id, expected=job) as worker:
            assert worker
            server.checkpoint_exports(
                output,
                worker,
                {
                    "feedpak": str(package),
                    "exports": {"gp5": str(scores["gp5"])},
                    "musicxml": str(scores["musicxml"]),
                    "export_diagnostics": {
                        k: {"interchange": v} for k, v in reports.items()
                    },
                },
            )
            worker.stage = "exports_verified"
            server.job_store.save(worker)
        if changed is not None:
            paths = dict(
                scores, package=package, report=output / "musicxml-interchange.json"
            )
            paths[changed].write_bytes(b"unexpected replacement")
        headers = {"Authorization": "Bearer token-alice"}
        with patch.object(
            server, "process_specialist_source"
        ) as inference, _client() as client:
            url = f"/api/jobs/{job_id}"
            state = client.get(url, headers=headers).json()
            assert "attempt_id" not in state and "artifact_path" not in state
            assert not inference.called
            if changed:
                assert state["status"] == "FAILED" and state["cleanup_required"]
                assert client.get(f"{url}/artifact", headers=headers).status_code == 409
                return
            assert state["status"] == "COMPLETED" and not state["cleanup_required"]
            result = client.get(f"{url}/report", headers=headers).json()
            for kind, report in reports.items():
                assert result[f"{kind}_interchange"] == report
            scores["musicxml"].write_bytes(b"changed later")
            (output / "gp5-interchange.json").write_bytes(b"{}")
            result = client.get(f"{url}/report", headers=headers).json()
            assert result["gp5_interchange"] is None
            assert result["musicxml_interchange"] is None
            assert result["additional_formats"] == ["gp5"]
            assert (
                client.get(
                    f"{url}/artifact?file_format=musicxml", headers=headers
                ).status_code
                == 404
            )
            package.write_bytes(b"changed later")
            assert client.get(f"{url}/artifact", headers=headers).status_code == 409

    def test_restart_skips_another_active_worker(
        self, test_environment: dict[str, Any]
    ) -> None:
        """A second server cannot declare another process's live worker interrupted."""
        store = JobStore(server.JOB_ROOT)
        job = store.save(
            JobState(
                job_id="9" * 32,
                owner_id="bob",
                source_kind="audio",
                source_name="song.wav",
                workflow="specialist",
            )
        )
        with store.attempt(job.job_id) as worker, _client():
            assert worker and worker.status == JobStatus.PROCESSING
            assert store.get(job.job_id) == worker


class TestArtifactRetrieval:
    """Tests for artifact download validation, archive integrity, and security guards."""

    @pytest.mark.asyncio
    async def test_full_lifecycle_artifact_download_and_integrity(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test end-to-end flow from submission to completion, artifact download, and zip inspection."""
        auth = {"Authorization": "Bearer token-alice"}

        async def fake_orchestrator(
            source: str, source_kind: str, output_dir: Path, **kwargs: Any
        ) -> dict[str, Any]:
            feedpak_path = Path(output_dir) / "output.feedpak"
            _create_mock_feedpak(feedpak_path)
            callback = kwargs.get("progress_callback")
            if callback:
                await callback("demucs_progress", {"progress": 0.3})
                await callback("transcription_progress", {"progress": 0.7})
            return {
                "feedpak": str(feedpak_path),
                "qa_completion": {"completed": False, "status": "skipped"},
            }

        with patch(
            "src.api.server.process_specialist_source",
            new=AsyncMock(side_effect=fake_orchestrator),
        ):
            with _client() as client:
                upload = (
                    "track.wav",
                    b"audio_raw_bytes",
                    "application/octet-stream",
                )
                submit_res = client.post(
                    "/api/process", files={"file": upload}, headers=auth
                )
                assert submit_res.status_code == 202
                generated_job_id = submit_res.json()["job_id"]

                final_state = await _wait_for_job_status(
                    generated_job_id, JobStatus.COMPLETED, timeout=5.0
                )
                assert final_state.status == JobStatus.COMPLETED
                assert final_state.progress == 1.0

                state_res = client.get(f"/api/jobs/{generated_job_id}", headers=auth)
                assert state_res.status_code == 200
                assert state_res.json()["status"] == "COMPLETED"

                artifact_res = client.get(
                    f"/api/jobs/{generated_job_id}/artifact", headers=auth
                )
                assert artifact_res.status_code == 200
                assert artifact_res.headers["content-type"] == "application/zip"
                assert f"{generated_job_id}.feedpak" in artifact_res.headers.get(
                    "content-disposition", ""
                )

                with zipfile.ZipFile(io.BytesIO(artifact_res.content)) as archive:
                    names = archive.namelist()
                    assert "manifest.yaml" in names
                    assert "arrangements/lead.json" in names

    def test_artifact_security_guards_and_state_checks(
        self, test_environment: dict[str, Any]
    ) -> None:
        """Test that artifact endpoint rejects uncompleted jobs, missing files, and path traversal."""
        auth = {"Authorization": "Bearer token-alice"}

        pending_job_id = "2" * 32
        pending_job = JobState(
            job_id=pending_job_id,
            owner_id="alice",
            source_name="pending.wav",
            source_kind="audio",
            status=JobStatus.PROCESSING,
        )
        server.job_store.save(pending_job)

        missing_job_id = "3" * 32
        missing_job = JobState(
            job_id=missing_job_id,
            owner_id="alice",
            source_name="missing.wav",
            source_kind="audio",
            status=JobStatus.COMPLETED,
            artifact_path=str(
                test_environment["output_root"] / missing_job_id / "absent.feedpak"
            ),
        )
        server.job_store.save(missing_job)

        traversal_job_id = "5" * 32
        traversal_job = JobState(
            job_id=traversal_job_id,
            owner_id="alice",
            source_name="escape.wav",
            source_kind="audio",
            status=JobStatus.COMPLETED,
            artifact_path=str(test_environment["data_root"] / "outside.feedpak"),
        )
        server.job_store.save(traversal_job)

        with _client() as client:
            resp_pending = client.get(
                f"/api/jobs/{pending_job_id}/artifact", headers=auth
            )
            assert resp_pending.status_code == 409

            resp_missing = client.get(
                f"/api/jobs/{missing_job_id}/artifact", headers=auth
            )
            assert resp_missing.status_code == 404

            resp_traversal = client.get(
                f"/api/jobs/{traversal_job_id}/artifact", headers=auth
            )
            assert resp_traversal.status_code == 403


class TestJobLogsRetrieval:
    """Tests for job logs and event retrieval."""

    def test_get_job_logs_returns_events_and_logs(
        self, test_environment: dict[str, Any], tmp_path: Path
    ) -> None:
        """Test retrieving logs and events for an owned job."""
        auth = {"Authorization": "Bearer token-alice"}
        job_id = "7" * 32
        job_state = JobState(
            job_id=job_id,
            owner_id="alice",
            source_name="logged_song.wav",
            source_kind="audio",
            status=JobStatus.COMPLETED,
        )
        server.job_store.save(job_state)
        server.job_events[job_id].append(
            {"id": "1", "event": "audio_start", "data": json.dumps({"file": "test"})}
        )

        with _client() as client:
            resp = client.get(f"/api/jobs/{job_id}/logs", headers=auth)
            assert resp.status_code == 200
            data = resp.json()
            assert data["job_id"] == job_id
            assert len(data["events"]) == 1
            assert data["events"][0]["event"] == "audio_start"

            bob_auth = {"Authorization": "Bearer token-bob"}
            bob_resp = client.get(f"/api/jobs/{job_id}/logs", headers=bob_auth)
            assert bob_resp.status_code == 403
