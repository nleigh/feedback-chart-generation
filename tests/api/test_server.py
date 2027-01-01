from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException, Response, UploadFile
from fastapi.testclient import TestClient

from src.api import server
from src.models.job import JobState, JobStatus
from src.pipeline.job_store import JobStore
from src.utils.demo import write_demo


class DummyRunner:
    """Capture submitted operations without starting GPU work."""

    def __init__(self) -> None:
        self.operations: dict[str, Callable[[], Awaitable[None]]] = {}

    def submit(self, job_id: str, operation: Callable[[], Awaitable[None]]) -> None:
        """Retain one operation."""
        self.operations[job_id] = operation

    def active_count(self) -> int:
        """Return retained operation count."""
        return len(self.operations)

    def is_active(self, job_id: str) -> bool:
        """Return whether this fixture retained an operation."""
        return job_id in self.operations

    def cancel(self, job_id: str) -> bool:
        """Remove an operation if present."""
        return self.operations.pop(job_id, None) is not None

    async def shutdown(self) -> None:
        """Clear retained operations."""
        self.operations.clear()


@pytest.fixture
def isolated_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DummyRunner:
    """Point API state at one temporary data root."""
    monkeypatch.setenv("API_TOKEN", "token-local")
    monkeypatch.delenv("API_TOKENS", raising=False)
    monkeypatch.setenv("API_DEPLOYMENT_MODE", "local")
    monkeypatch.setenv("PIPELINE_ENV", "development")
    output = tmp_path / "output"
    staging = tmp_path / "staging"
    output.mkdir()
    staging.mkdir()
    runner = DummyRunner()
    monkeypatch.setattr(server, "OUTPUT_ROOT", output)
    monkeypatch.setattr(server, "STAGING_ROOT", staging)
    monkeypatch.setattr(server, "job_store", JobStore(output / "jobs"))
    monkeypatch.setattr(server, "job_runner", runner)
    monkeypatch.setattr(server, "MAX_ACTIVE_JOBS", 10)
    monkeypatch.setattr(server, "job_events", defaultdict(list))
    monkeypatch.setattr(server, "job_event_counters", defaultdict(int))
    monkeypatch.setattr(server, "subscribers", defaultdict(set))
    server.submission_times.clear()
    return runner


class TestServer:
    """Tests for the durable API contract."""

    def test_demo_edit_and_export_without_charting_runtime(
        self, isolated_server: DummyRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Open and export the generated fixture with upload charting unavailable."""
        monkeypatch.setattr(server, "find_spec", lambda _: None)
        monkeypatch.setattr(server, "_studio_roots", lambda: [server.OUTPUT_ROOT])
        audio, _ = write_demo(server.OUTPUT_ROOT / "demo")
        headers = {"Authorization": "Bearer token-local"}
        with TestClient(
            server.app, base_url="http://localhost", client=("127.0.0.1", 50000)
        ) as client:
            response = client.get("/api/studio/charts", headers=headers)
            assert response.status_code == 200
            chart_id = response.json()["charts"][0]["chart_id"]
            endpoint = f"/api/studio/charts/{chart_id}"
            chart = client.get(endpoint, headers=headers).json()
            assert len(chart["notes"]) == 36
            notes = chart["notes"][1:]
            response = client.post(
                f"{endpoint}/export", headers=headers, json={"notes": notes}
            )
            assert response.status_code == 200, response.text
            exported = response.json()
            assert exported["note_count"] == 35
            assert exported["validated"] is True
            assert exported["musicxml"]
            response = client.post(
                "/api/process",
                headers=headers,
                files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
            )
            assert response.status_code == 503

    def test_pipeline_capabilities(self, isolated_server: DummyRunner) -> None:
        """Publish preset defaults and discovered backend readiness without inference."""
        with TestClient(
            server.app, base_url="http://localhost", client=("127.0.0.1", 50000)
        ) as client:
            response = client.get(
                "/api/pipeline/capabilities",
                headers={"Authorization": "Bearer token-local"},
            )
        assert response.status_code == 200
        capabilities = response.json()
        presets = {entry["id"]: entry for entry in capabilities["presets"]}
        assert set(presets) == {"default", "fast", "low_vram", "full_band"}
        assert "gp5" in presets["full_band"]["exporters"]
        assert {entry["id"] for entry in capabilities["stages"]["separator"]} >= {
            "bs_roformer",
            "htdemucs_6s",
            "none",
        }

    @pytest.mark.asyncio
    async def test_specialist_report_and_review_materials_are_owned(
        self, isolated_server
    ):
        import json
        from zipfile import ZipFile

        job_id = "e" * 32
        output = server.OUTPUT_ROOT / job_id
        sheets = output / "specialist/visual_sheets"
        sheets.mkdir(parents=True)
        (sheets / "sheet.png").write_bytes(b"image fixture")
        packet = sheets.parent / "frontier_qa_packet.json"
        packet.write_text('{"review_completed": false}')
        artifact = output / "song.feedpak"
        with ZipFile(artifact, "w") as archive:
            archive.writestr(
                "arrangements/lead.json",
                json.dumps(
                    {"notes": [{"time": 1.0, "string": 1, "fret": 3, "sus": 0.2}]}
                ),
            )
        state = JobState(
            job_id=job_id,
            owner_id="owner-a",
            source_name="song",
            source_kind="audio",
            workflow="specialist",
            qa_mode="both",
            status=JobStatus.COMPLETED,
            artifact_path=str(artifact),
            qa_completion={
                "completed": False,
                "status": "pending_review",
                "vocal_octave_listening_status": "pending_review",
            },
            model_summary={"separation": "BS-Roformer"},
        )
        server.job_store.save(state)
        report = await server.job_report(job_id, "owner-a")
        assert report["note_count"] == 1
        assert report["additional_formats"] == []
        for kind, path in (
            ("gp5", output / "song.gp5"),
            ("musicxml", sheets.parent / "lead_tab.musicxml"),
        ):
            path.write_bytes(b"score")
            assert (
                kind
                in (await server.job_report(job_id, "owner-a"))["additional_formats"]
            )
            assert (
                Path((await server.download_artifact(job_id, "owner-a", kind)).path)
                == path
            )
            with pytest.raises(HTTPException) as denied_format:
                await server.download_artifact(job_id, "owner-b", kind)
            assert denied_format.value.status_code == 403
        assert report["qa_completion"]["completed"] is False
        assert report["model_summary"] == {"separation": "BS-Roformer"}
        for kind, download in (
            ("rhythm", server.download_rhythm_listening),
            ("keyboard", server.download_keyboard_listening),
            ("vocal_octave", server.download_vocal_octave_listening),
        ):
            key = f"{kind}_listening_available"
            assert report[key] is False
            with pytest.raises(HTTPException) as missing:
                await download(job_id, "owner-a")
            assert missing.value.status_code == 404
            listening_packet = sheets.parent / f"{kind}_listening.zip"
            with ZipFile(listening_packet, "w") as archive:
                archive.writestr("index.html", "listening fixture")
            assert (await server.job_report(job_id, "owner-a"))[key] is True
            response = await download(job_id, "owner-a")
            assert response.media_type == "application/zip"
            assert Path(response.path) == listening_packet
            with pytest.raises(HTTPException) as denied:
                await download(job_id, "owner-b")
            assert denied.value.status_code == 403
        state.qa_completion = {"completed": False}
        server.job_store.save(state)
        assert not (await server.job_report(job_id, "owner-a"))[
            "vocal_octave_listening_available"
        ]
        assert (await server.list_qa_images(job_id, "owner-a"))["images"] == [
            "sheet.png"
        ]
        assert (
            Path((await server.download_frontier_packet(job_id, "owner-a")).path)
            == packet
        )
        with pytest.raises(HTTPException) as error:
            await server.download_frontier_packet(job_id, "owner-b")
        assert error.value.status_code == 403
        with pytest.raises(HTTPException) as error:
            await server.replay_job(job_id, "owner-a")
        assert error.value.status_code == 409

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source_kind", ["audio"])
    async def test_new_submissions_use_specialist_without_crnn(
        self, isolated_server, monkeypatch, source_kind
    ) -> None:
        if source_kind == "url":
            response = await server.process_url(
                "https://youtu.be/example", "owner-a", "both", compact_grips=True
            )
        else:
            suffix = ".wav"
            response = await server.process_file(
                UploadFile(filename="song" + suffix, file=BytesIO(b"fixture")),
                "owner-a",
                "both",
                compact_grips=True,
                preset="fast",
                separator="roformer",
                stage1_backend="tart",
                corroborator="auto",
                exporters="feedpak,gp5",
            )
        job_id = response["job_id"]
        state = server.job_store.get(job_id)
        assert state.workflow == "specialist"
        assert state.qa_mode == "both"
        assert state.melody_mode == "adaptive"
        assert state.compact_grips is True
        assert state.preset == "fast"

        def forbidden():
            raise AssertionError("Specialist jobs must not resolve CRNN")

        monkeypatch.setattr(server, "_resolve_crnn_checkpoint", forbidden)
        qa = {"status": "pending_review", "completed": False}
        _, package = write_demo(server.OUTPUT_ROOT / job_id)
        operation = AsyncMock(
            return_value={
                "feedpak": str(package),
                "qa_completion": qa,
                "separator": "bs_roformer",
                "stage1_backend": "tart",
                "corroborator": {
                    "backend": "muscriptor_lora",
                    "role_programs": [29],
                    "model": "E:/private/model.safetensors",
                },
                "tart_run": {
                    "cache_hit": True,
                    "identity": {
                        "finetuned_stage1": True,
                        "stage1_checkpoint": {"path": "E:/private/stage1.pth"},
                        "audiofret_checkpoint": {"path": "E:/private/voicing.pt"},
                    },
                },
            }
        )
        monkeypatch.setattr(server, "process_specialist_source", operation)
        await isolated_server.operations[job_id]()
        saved = server.job_store.get(job_id)
        assert saved.status == JobStatus.COMPLETED
        assert saved.qa_completion == qa
        assert saved.model_summary == {
            "separation": "BS-Roformer",
            "pitch_detection": "TART (fine-tuned Stage 1)",
            "fretboard_voicing": "AudioFret",
            "corroboration": "MuScriptor LoRA (program 29)",
            "transcription_reuse": "Verified cached tab",
        }
        assert operation.await_args.args[1] == source_kind
        assert operation.await_args.kwargs["qa_mode"] == "both"
        assert operation.await_args.kwargs["melody_mode"] == "adaptive"
        assert operation.await_args.kwargs["compact_grips"] is True
        assert operation.await_args.kwargs["preset"] == "fast"
        assert operation.await_args.kwargs["separator"] == "roformer"
        assert operation.await_args.kwargs["stage1_backend"] == "tart"
        assert operation.await_args.kwargs["corroborator"] == "auto"
        assert operation.await_args.kwargs["exporters"] == ("feedpak", "gp5")

    @pytest.mark.parametrize(
        "model_options",
        [
            {"preset": "unknown"},
            {"separator": "unknown"},
            {"exporters": "musicxml"},
            {"stage1_backend": "muscriptor_lora", "corroborator": "yourmt3"},
        ],
    )
    def test_invalid_pipeline_choices_are_rejected(
        self, isolated_server: DummyRunner, model_options: dict[str, str]
    ) -> None:
        """Reject unavailable option combinations before staging an upload."""
        with TestClient(
            server.app, base_url="http://localhost", client=("127.0.0.1", 50000)
        ) as client:
            response = client.post(
                "/api/process",
                files={"file": ("song.wav", b"RIFF", "audio/wav")},
                data=model_options,
                headers={"Authorization": "Bearer token-local"},
            )
        assert response.status_code == 422
        assert not isolated_server.operations

    @pytest.mark.asyncio
    async def test_specialist_cancellation_does_not_publish(
        self, isolated_server, monkeypatch
    ):
        import asyncio

        state = JobState(
            job_id="f" * 32,
            owner_id="owner-a",
            source_name="song",
            source_kind="audio",
            workflow="specialist",
        )
        server.job_store.save(state)
        monkeypatch.setattr(
            server,
            "process_specialist_source",
            AsyncMock(side_effect=asyncio.CancelledError),
        )
        with pytest.raises(asyncio.CancelledError):
            await server._execute_job(state.job_id, "song", "audio")
        saved = server.job_store.get(state.job_id)
        assert saved.status == JobStatus.CANCELLED
        assert saved.artifact_path is None

    def test_unknown_qa_mode_is_rejected(self, isolated_server):
        with TestClient(
            server.app, base_url="http://localhost", client=("127.0.0.1", 50000)
        ) as client:
            response = client.post(
                "/api/process",
                files={"file": ("song.wav", b"RIFF", "audio/wav")},
                data={"qa_mode": "pretend_complete"},
                headers={"Authorization": "Bearer token-local"},
            )
        assert response.status_code == 422
        assert not isolated_server.operations

    def test_unknown_melody_mode_is_rejected(self, isolated_server):
        """Reject unknown arrangement policies before creating a job."""
        with TestClient(
            server.app, base_url="http://localhost", client=("127.0.0.1", 50000)
        ) as client:
            response = client.post(
                "/api/process",
                files={"file": ("song.wav", b"RIFF", "audio/wav")},
                data={"melody_mode": "invent_notes"},
                headers={"Authorization": "Bearer token-local"},
            )
        assert response.status_code == 422
        assert not isolated_server.operations

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source_kind", ["audio"])
    @pytest.mark.parametrize("invalid_config", [False, True])
    async def test_checkpoint_failure_is_durable_without_pipeline_work(
        self, isolated_server, monkeypatch, source_kind, invalid_config
    ) -> None:
        state = JobState(
            job_id="a" * 32,
            owner_id="owner-a",
            source_name="song",
            source_kind=source_kind,
        )
        server.job_store.save(state)

        def resolve():
            if invalid_config:
                raise FileNotFoundError("Configured CRNN checkpoint is not a file")
            return None

        monkeypatch.setattr(server, "_resolve_crnn_checkpoint", resolve)
        operations = []
        for name in ("process_single_audio_file",):
            operation = AsyncMock()
            monkeypatch.setattr(server, name, operation)
            operations.append(operation)
        await server._execute_job(state.job_id, "song", source_kind)
        saved = server.job_store.get(state.job_id)
        assert saved.status == JobStatus.FAILED
        assert "CRNN checkpoint" in saved.error
        assert saved.artifact_path is None
        for operation in operations:
            operation.assert_not_called()

    @pytest.mark.asyncio
    async def test_api_never_requests_random_weights(
        self, isolated_server, monkeypatch, tmp_path
    ) -> None:
        checkpoint = tmp_path / "weights.pt"
        checkpoint.write_bytes(b"mocked inference")
        monkeypatch.setattr(server, "CRNN_CHECKPOINT_PATH", str(checkpoint))
        monkeypatch.setattr(server, "_resolve_crnn_checkpoint", lambda: str(checkpoint))
        state = JobState(
            job_id="d" * 32, owner_id="owner-a", source_name="song", source_kind="audio"
        )
        server.job_store.save(state)
        operation = AsyncMock(return_value="artifact.feedpak")
        monkeypatch.setattr(server, "process_single_audio_file", operation)
        await server._execute_job(state.job_id, "song", "audio")
        assert server.job_store.get(state.job_id).status == JobStatus.COMPLETED
        assert operation.await_args.kwargs["crnn_checkpoint_path"] == str(checkpoint)
        assert (
            operation.await_args.kwargs["crnn_allow_random_init_for_testing"] is False
        )

    @pytest.mark.asyncio
    async def test_upload_is_isolated_by_job(
        self, isolated_server: DummyRunner
    ) -> None:
        upload = UploadFile(filename="../song.wav", file=BytesIO(b"audio"))

        response = await server.process_file(upload, "owner-a")

        job_id = response["job_id"]
        state = server.job_store.get(job_id)
        assert state is not None
        assert state.source_name == "song.wav"
        assert Path(state.staged_path or "").read_bytes() == b"audio"
        assert Path(state.staged_path or "").parent.name == job_id
        assert job_id in isolated_server.operations

    @pytest.mark.asyncio
    async def test_owner_cannot_read_another_job(
        self, isolated_server: DummyRunner
    ) -> None:
        state = JobState(
            job_id="b" * 32,
            owner_id="owner-a",
            source_name="song.wav",
            source_kind="audio",
        )
        server.job_store.save(state)

        with pytest.raises(HTTPException) as error:
            await server.get_job(state.job_id, "owner-b")

        assert error.value.status_code == 403

    @pytest.mark.asyncio
    async def test_artifact_must_remain_inside_output_root(
        self, isolated_server: DummyRunner, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside.feedpak"
        outside.write_bytes(b"archive")
        state = JobState(
            job_id="c" * 32,
            owner_id="owner-a",
            source_name="song.wav",
            source_kind="audio",
            status=JobStatus.COMPLETED,
            artifact_path=str(outside),
        )
        server.job_store.save(state)

        with pytest.raises(HTTPException) as error:
            await server.download_artifact(state.job_id, "owner-a")

        assert error.value.status_code == 403

    @pytest.mark.asyncio
    async def test_completed_artifact_is_downloadable(
        self, isolated_server: DummyRunner
    ) -> None:
        artifact = server.OUTPUT_ROOT / ("d" * 32) / "song.feedpak"
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b"archive")
        state = JobState(
            job_id="d" * 32,
            owner_id="owner-a",
            source_name="song.wav",
            source_kind="audio",
            status=JobStatus.COMPLETED,
            artifact_path=str(artifact),
        )
        server.job_store.save(state)

        response = await server.download_artifact(state.job_id, "owner-a")

        assert Path(response.path) == artifact

    @pytest.mark.asyncio
    @pytest.mark.parametrize("blocked", ["read", "close"])
    async def test_repeated_cancellation_drains_upload(
        self, isolated_server: DummyRunner, blocked: str
    ) -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        spool = BytesIO(b"audio")

        class SlowUpload(UploadFile):
            async def read(self, size: int = -1) -> bytes:
                if blocked == "read":
                    entered.set()
                    await release.wait()
                return spool.read(size)

            async def close(self) -> None:
                if blocked == "close":
                    entered.set()
                    await release.wait()
                spool.close()

        destination = server.STAGING_ROOT / "job" / "song.wav"
        upload = SlowUpload(filename="song.wav", file=spool)
        task = asyncio.create_task(server._save_upload(upload, destination))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            for _ in range(3):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
                assert not spool.closed
                assert destination.exists()
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
        assert task.cancelled()
        assert spool.closed
        assert not destination.exists()

    @pytest.mark.asyncio
    async def test_upload_limit_removes_partial_file(
        self, isolated_server: DummyRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 3)
        destination = server.STAGING_ROOT / "job" / "song.wav"
        upload = UploadFile(filename="song.wav", file=BytesIO(b"large"))

        with pytest.raises(HTTPException) as error:
            await server._save_upload(upload, destination)

        assert error.value.status_code == 413
        assert not destination.exists()

    def test_websocket_starts_with_owned_snapshot(
        self, isolated_server: DummyRunner
    ) -> None:
        state = JobState(
            job_id="e" * 32,
            owner_id="local-user",
            source_name="song.wav",
            source_kind="audio",
        )
        server.job_store.save(state)

        with TestClient(
            server.app,
            base_url="http://localhost",
            client=("127.0.0.1", 50000),
            headers={"Origin": "http://localhost:5173"},
        ) as client:
            with client.websocket_connect(
                f"ws://localhost/ws/jobs/{state.job_id}",
                headers={"Authorization": "Bearer token-local"},
            ) as websocket:
                payload = websocket.receive_json()

        assert payload["type"] == "snapshot"
        assert payload["data"]["job_id"] == state.job_id


@pytest.mark.asyncio
async def test_readyz_payload_shape() -> None:
    """Keep response fields stable for container probes."""
    payload = await server.readyz(Response())
    assert "checkpoint_ready" in payload


async def test_recover_upload_without_duplicate_job(
    isolated_server: DummyRunner,
) -> None:
    """Replays match both the media and the owner of the submission."""
    key = "f" * 32

    async def send(data: bytes) -> dict[str, str]:
        return await server.process_file(
            UploadFile(filename="song.wav", file=BytesIO(data)),
            "owner-a",
            submission_id=key,
        )

    job_id = server._identity("owner-a", key)[:32]
    other = JobStore(server.job_store.root)
    with other.submission(job_id) as reserved:
        assert reserved and server._staging_protected(server.STAGING_ROOT / job_id)
        with pytest.raises(HTTPException) as duplicate:
            await send(b"other")
        assert duplicate.value.status_code == 409
        assert not isolated_server.operations
    accepted = await send(b"song")
    replay = await send(b"song")
    assert accepted["job_id"] == replay["job_id"]
    assert len(isolated_server.operations) == 1
    assert (await server.reconnect_submission(key, "owner-a"))["job_id"] == accepted[
        "job_id"
    ]
    with pytest.raises(HTTPException) as changed:
        await send(b"other")
    assert changed.value.status_code == 409
    with pytest.raises(HTTPException) as unknown:
        await server.reconnect_submission(key, "owner-b")
    assert unknown.value.status_code == 404


@pytest.mark.asyncio
async def test_portable_upload_name_spotlight_and_invalid_job(
    isolated_server: DummyRunner,
) -> None:
    response = await server.process_file(
        UploadFile(filename=r"folder\song.wav", file=BytesIO(b"audio")),
        "owner-a",
        "both",
        melody_mode="spotlight",
    )
    assert response["filename"] == "song.wav"
    assert server.job_store.get(response["job_id"]).melody_mode == "spotlight"
    with pytest.raises(HTTPException) as exc:
        server._get_owned_job("invalid", "owner-a")
    assert exc.value.status_code == 422


@pytest.mark.asyncio
async def test_cancel_delayed_and_active_upload(
    isolated_server: DummyRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop pending submissions by owner and ID without racing a delayed upload."""
    monkeypatch.setattr(server, "cancelled_uploads", {})
    key = "b" * 32

    async def upload(owner: str) -> dict[str, str]:
        return await server.process_file(
            UploadFile(filename="song.wav", file=BytesIO(b"input")),
            owner,
            submission_id=key,
        )

    with pytest.raises(HTTPException) as invalid:
        await server.cancel_submission("bad", "owner")
    assert invalid.value.status_code == 422
    assert await server.cancel_submission(key, "one") == {"status": "CANCELLED"}
    with pytest.raises(HTTPException, match="cancelled"):
        await upload("one")
    accepted = await upload("two")
    assert await server.cancel_submission(key, "two") == {
        "job_id": accepted["job_id"],
        "status": "CANCELLED",
    }
    assert not isolated_server.operations
    save = server._save_upload

    async def cancel_during_upload(file: UploadFile, destination: Path | None) -> str:
        assert destination is not None
        digest = await save(file, destination)
        assert destination.read_bytes() == b"input"
        assert await server.cancel_submission(key, "three") == {"status": "CANCELLED"}
        return digest

    monkeypatch.setattr(server, "_save_upload", cancel_during_upload)
    with pytest.raises(HTTPException, match="cancelled"):
        await upload("three")
    job_id = server._identity("three", key)[:32]
    assert server.job_store.get(job_id) is None
    assert not (server.STAGING_ROOT / job_id / "song.wav").exists()
    assert job_id not in server.pending_uploads and not isolated_server.operations
