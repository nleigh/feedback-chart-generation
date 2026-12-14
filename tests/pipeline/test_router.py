from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.router import route_audio
from src.pipeline.telemetry import telemetry


@pytest.fixture
def checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Supply a file only for tests with mocked model inference."""
    ckpt = tmp_path / "dummy.ckpt"
    ckpt.write_bytes(b"mocked inference fixture")
    monkeypatch.setattr(
        "src.pipeline.router.require_crnn_checkpoint", lambda *a, **k: str(ckpt)
    )
    return str(ckpt)


@pytest.mark.asyncio
async def test_missing_checkpoint_fails_before_ingestion(tmp_path: Path) -> None:
    with (
        patch(
            "src.models.checkpoints.resolve_default_crnn_checkpoint", return_value=None
        ),
        patch("src.pipeline.router.GPUWorker") as worker,
    ):
        with pytest.raises(ValueError, match="CRNN_MODEL_CONTRACT is required"):
            await route_audio(str(tmp_path / "work"), audio_path="song.wav")
        worker.assert_not_called()
        assert not (tmp_path / "work").exists()


def _stage_count(stage_name: str) -> float:
    labels = {"stage_name": stage_name}
    for metric in telemetry.stage_duration.collect():
        for sample in metric.samples:
            if (
                sample.name == "feedback_stage_duration_seconds_count"
                and sample.labels == labels
            ):
                return float(sample.value)
    return 0.0


@pytest.mark.asyncio
@patch("src.pipeline.router.GPUWorker")
@patch("src.pipeline.router.transcribe_guitar_logits")
async def test_route_audio_success(
    mock_transcribe_guitar: MagicMock,
    mock_gpu_worker_cls: MagicMock,
    tmp_path: Path,
    checkpoint: str,
) -> None:
    stage_names = (
        "prepare_audio",
        "demucs_separation",
        "crnn_transcription",
        "whisperx_alignment",
    )
    counts_before = {stage: _stage_count(stage) for stage in stage_names}
    mock_whisperx_module = MagicMock()
    mock_lyrics = [{"t": 0.1, "d": 0.2, "w": "test"}]
    mock_whisperx_module.transcribe_lyrics = MagicMock(return_value=mock_lyrics)

    mock_worker_instance = MagicMock()
    future: asyncio.Future[dict[str, str]] = asyncio.Future()
    future.set_result(
        {
            "guitar": "/path/to/guitar.wav",
            "vocals": "/path/to/vocals.wav",
        }
    )

    async def mock_enqueue(audio_path: str) -> asyncio.Future[dict[str, str]]:
        return future

    async def mock_process() -> None:
        pass

    mock_worker_instance.enqueue = mock_enqueue
    mock_worker_instance.process = mock_process
    mock_gpu_worker_cls.return_value = mock_worker_instance

    mock_logits = MagicMock()
    mock_transcribe_guitar.return_value = mock_logits

    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    work_dir = tmp_path / "work"

    with patch.dict(sys.modules, {"src.ml.whisperx_runner": mock_whisperx_module}):
        res = await route_audio(
            str(work_dir),
            audio_path=str(audio),
            crnn_checkpoint_path=checkpoint,
        )

    assert res["guitar_logits"] is mock_logits
    assert res["lyrics"] == mock_lyrics
    assert res["stems"]["guitar"] == "/path/to/guitar.wav"
    for stage in stage_names:
        assert _stage_count(stage) == counts_before[stage] + 1


@pytest.mark.asyncio
async def test_route_audio_requires_audio_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Must provide audio_path"):
        await route_audio(str(tmp_path))
