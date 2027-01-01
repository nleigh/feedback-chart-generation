"""Tests for standards-compliant Server-Sent Events (SSE) contract."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from src.api import server
from src.models.job import JobState, JobStatus
from src.pipeline.job_store import JobStore


class TestSSE:
    """Test suite for SSE formatting, reconnection replay, and keepalive."""

    @pytest.mark.asyncio
    async def test_sse_endpoint_yields_valid_format_and_reconnection(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = tmp_path / "output"
        output.mkdir()
        store = JobStore(output / "jobs")
        monkeypatch.setattr(server, "OUTPUT_ROOT", output)
        monkeypatch.setattr(server, "job_store", store)
        server.job_events.clear()

        job_id = "e" * 32
        state = JobState(
            job_id=job_id,
            owner_id="local-user",
            source_name="guitar.wav",
            source_kind="audio",
            status=JobStatus.PROCESSING,
            stage="demucs_separation",
            progress=0.2,
        )
        store.save(state)

        # Populate history
        await server.emit_progress(job_id, "step_1", {"progress": 0.3})
        await server.emit_progress(job_id, "step_2", {"progress": 0.6})

        # Test request handler directly
        resp = await server.progress_stream(
            job_id, owner_id="local-user", last_event_id="1"
        )
        assert resp.ping_interval == 15

        gen = resp.body_iterator
        # Should replay event id 2
        replayed = await anext(gen)
        assert replayed["id"] == "2"
        assert replayed["event"] == "step_2"
        assert "0.6" in replayed["data"]
        await gen.aclose()

        monkeypatch.setattr(server, "MAX_JOB_EVENTS", 2)
        await server.emit_progress(job_id, "step_3", {"progress": 0.7})
        for cursor in ("0", "99", "9" * 5000):
            response = await server.progress_stream(job_id, "local-user", cursor)
            events = response.body_iterator
            snapshot = await asyncio.wait_for(anext(events), 1)
            assert snapshot["event"] == "snapshot"
            assert snapshot["id"] == "3"
            await events.aclose()

        monkeypatch.setattr(server, "MAX_JOB_EVENTS", 10)
        response = await server.progress_stream(job_id, "local-user", "1")
        events = response.body_iterator
        assert (await anext(events))["id"] == "2"
        await server.emit_progress(job_id, "step_4", {})
        assert (await anext(events))["id"] == "3"
        assert (await anext(events))["id"] == "4"
        await server.emit_progress(job_id, "step_5", {})
        assert (await anext(events))["id"] == "5"
        await events.aclose()
        assert job_id not in server.subscribers

    @pytest.mark.asyncio
    async def test_emit_progress_stores_event_history_and_replays(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = tmp_path / "output"
        output.mkdir()
        store = JobStore(output / "jobs")
        monkeypatch.setattr(server, "OUTPUT_ROOT", output)
        monkeypatch.setattr(server, "job_store", store)
        server.job_events.clear()

        job_id = "d" * 32
        state = JobState(
            job_id=job_id,
            owner_id="local-user",
            source_name="guitar.wav",
            source_kind="audio",
            status=JobStatus.PROCESSING,
        )
        store.save(state)

        # Emit 2 progress events
        await server.emit_progress(job_id, "demucs_step", {"progress": 0.5})
        await server.emit_progress(job_id, "crnn_step", {"progress": 0.8})

        assert len(server.job_events[job_id]) == 2
        assert server.job_events[job_id][0]["id"] == "1"
        assert server.job_events[job_id][1]["id"] == "2"
