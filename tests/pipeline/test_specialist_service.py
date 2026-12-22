"""Exercise source adaptation without loading specialist models."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from zipfile import ZipFile

import pytest

from src.pipeline import specialist_service as service


class TestSpecialistService:
    """Keep source extraction, validation and worker selection observable."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source_kind", ["audio"])
    async def test_sources_share_worker_and_qa(
        self, tmp_path, monkeypatch, source_kind
    ):
        audio = tmp_path / "input.wav"
        audio.write_bytes(b"fixture")
        monkeypatch.setattr(
            service, "probe_audio_media", lambda _: SimpleNamespace(duration_sec=12)
        )
        monkeypatch.setattr(service, "find_ffmpeg", lambda: "ffmpeg")

        async def convert(command, **kwargs):
            Path(command[-1]).write_bytes(b"normalized")
            return SimpleNamespace(returncode=0, stderr="")

        monkeypatch.setattr(service, "run_owned_command_async", convert)

        async def worker(config, callback):
            assert Path(config["audio_path"]).read_bytes() == b"normalized"
            assert config["qa_mode"] == "both"
            assert config["melody_mode"] == "vocal"
            assert config["compact_grips"] is True
            recipe = config["pipeline_config"]
            assert recipe["separator"] == "none"
            assert recipe["corroborator"] == "off"
            assert recipe["stage1_backend"] == "tart"
            assert recipe["max_notes_per_chunk"] == 24
            assert "reference_xml" not in config
            artifact = Path(config["output_dir"]) / "song.feedpak"
            with ZipFile(artifact, "w") as archive:
                archive.writestr("fixture.json", json.dumps(config))
            return {"feedpak": str(artifact), "qa_completion": {"completed": False}}

        monkeypatch.setattr(service, "run_song_worker", worker)
        validate = Mock()
        monkeypatch.setattr("src.packaging.validation.validate_package", validate)
        result = await service.process_specialist_source(
            str(audio),
            source_kind,
            tmp_path / "out",
            qa_mode="both",
            melody_mode="vocal",
            compact_grips=True,
            preset="low_vram",
            separator="none",
            stage1_backend="tart",
            progress_callback=AsyncMock(),
        )
        assert Path(result["feedpak"]).is_file()
        validate.assert_called_once()
        assert validate.call_args.args[0].namelist() == ["fixture.json"]

    @pytest.mark.asyncio
    async def test_long_recording_never_reaches_chart_worker(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            service, "probe_audio_media", lambda _: SimpleNamespace(duration_sec=601)
        )
        worker = AsyncMock()
        monkeypatch.setattr(service, "run_song_worker", worker)
        with pytest.raises(ValueError, match="10 minutes"):
            await service.process_specialist_source(
                "long.wav",
                "audio",
                tmp_path,
                qa_mode="none",
                progress_callback=AsyncMock(),
            )
        worker.assert_not_called()


@pytest.mark.asyncio
async def test_decoded_duration_checked_before_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        service,
        "probe_audio_media",
        Mock(side_effect=[SimpleNamespace(duration_sec=t) for t in (10, 601)]),
    )
    monkeypatch.setattr(service, "find_ffmpeg", lambda: "ffmpeg")

    async def convert(command, **kwargs):
        Path(command[-1]).write_bytes(b"normalized")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(service, "run_owned_command_async", convert)
    worker = AsyncMock()
    monkeypatch.setattr(service, "run_song_worker", worker)
    with pytest.raises(ValueError, match="10 minutes"):
        await service.process_specialist_source(
            "song.wav", "audio", tmp_path, qa_mode="none", progress_callback=AsyncMock()
        )
    worker.assert_not_called()


@pytest.mark.asyncio
async def test_single_file_rejects_long_audio_before_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.pipeline.orchestrator import process_single_audio_file

    monkeypatch.setattr(
        "src.audio.long_audio_splitter.probe_audio_media",
        Mock(return_value=SimpleNamespace(duration_sec=601)),
    )
    with pytest.raises(ValueError, match="chart-long"):
        await process_single_audio_file("song.wav", str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()
