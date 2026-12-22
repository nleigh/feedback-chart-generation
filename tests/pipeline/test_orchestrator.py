from __future__ import annotations

import tempfile
from pathlib import Path
from src.models.metadata import SongMetadata
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.pipeline.orchestrator import run_pipeline
from src.pipeline.telemetry import telemetry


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
@patch("src.pipeline.orchestrator.route_audio", new_callable=AsyncMock)
@patch("src.pipeline.orchestrator.extract_notes_from_logits")
@patch("src.pipeline.orchestrator.serialize_arrangement")
@patch("src.pipeline.orchestrator.build_manifest")
@patch("src.pipeline.orchestrator.create_feedpak")
@patch("src.pipeline.orchestrator.find_audio_files")
@patch("src.pipeline.orchestrator.read_processed_hashes")
@patch("src.pipeline.orchestrator.append_processed_hash")
@patch("src.pipeline.orchestrator.compute_md5")
async def test_run_pipeline_success(
    mock_compute_md5: MagicMock,
    mock_append_hash: MagicMock,
    mock_read_hashes: MagicMock,
    mock_find_files: MagicMock,
    mock_create_feedpak: MagicMock,
    mock_build_manifest: MagicMock,
    mock_serialize_arrangement: MagicMock,
    mock_extract_notes: MagicMock,
    mock_route_audio: AsyncMock,
) -> None:
    stage_names = ("qa_pass", "manifest_building", "feedpak_assembly")
    counts_before = {stage: _stage_count(stage) for stage in stage_names}
    with tempfile.TemporaryDirectory() as td:
        input_dir = str(Path(td) / "input")
        output_dir = str(Path(td) / "output")
        log_file = str(Path(td) / "log.txt")

        # Mock dependencies
        mock_read_hashes.return_value = {"already_done_hash"}

        mock_find_files.return_value = ["already_done.wav", "new_track.wav"]

        def mock_md5(path: str) -> str:
            if "already_done" in path:
                return "already_done_hash"
            return "new_hash"

        mock_compute_md5.side_effect = mock_md5

        guitar_stem = str(Path(td) / "guitar.wav")
        vocals_stem = str(Path(td) / "vocals.wav")
        Path(guitar_stem).write_bytes(b"RIFF")
        Path(vocals_stem).write_bytes(b"RIFF")

        mock_route_audio.return_value = {
            "guitar_logits": MagicMock(),
            "metadata": SongMetadata(
                title="Declared", artist="Artist", album="Album", year=2000, tempo=120
            ),
            "lyrics": [{"t": 0, "d": 1, "w": "test"}],
            "stems": {"guitar": guitar_stem, "vocals": vocals_stem},
        }
        mock_extract_notes.return_value = [{"time": 0}]
        mock_serialize_arrangement.return_value = '{"chart": "data"}'
        mock_build_manifest.return_value = "title: new_track"

        # Execute
        with patch(
            "src.audio.long_audio_splitter.probe_audio_media",
            return_value=MagicMock(duration_sec=12),
        ):
            await run_pipeline(input_dir, output_dir, log_file)

        # Verify
        mock_find_files.assert_called_once_with(input_dir)
        mock_read_hashes.assert_called_once_with(log_file)

        mock_route_audio.assert_called_once()
        assert mock_route_audio.call_args.kwargs["audio_path"] == "new_track.wav"

        mock_extract_notes.assert_called_once()
        mock_serialize_arrangement.assert_called_once()
        mock_build_manifest.assert_called_once()

        expected_output = str(Path(output_dir) / "new_hash.feedpak")
        mock_create_feedpak.assert_called_once_with(
            expected_output,
            "title: new_track",
            {
                "arrangements/guitar.json": '{"chart": "data"}',
                "arrangements/vocals.json": '{"lyrics": [{"time": 0.0, "length": 1.0, "lyric": "test"}]}',
            },
            {"stems/guitar.wav": guitar_stem, "stems/vocals.wav": vocals_stem},
        )

        mock_append_hash.assert_called_once_with(log_file, "new_hash")
        for stage in stage_names:
            assert _stage_count(stage) == counts_before[stage] + 1


@pytest.mark.asyncio
@patch("src.pipeline.orchestrator.route_audio", new_callable=AsyncMock)
@patch("src.pipeline.orchestrator.find_audio_files")
@patch("src.pipeline.orchestrator.compute_md5")
@patch("src.pipeline.orchestrator.append_processed_hash")
async def test_run_pipeline_error_handling(
    mock_append_hash: MagicMock,
    mock_compute_md5: MagicMock,
    mock_find_files: MagicMock,
    mock_route_audio: AsyncMock,
) -> None:
    with tempfile.TemporaryDirectory() as td:
        input_dir = str(Path(td) / "input")
        output_dir = str(Path(td) / "output")
        log_file = str(Path(td) / "log.txt")

        # Create an empty log file so read_processed_hashes succeeds normally
        Path(log_file).touch()

        mock_find_files.return_value = ["error_track.wav"]
        mock_compute_md5.return_value = "error_hash"

        # Simulate exception during routing
        mock_route_audio.side_effect = RuntimeError("Demucs failed")

        # The orchestrator catches the exception and logs it, so run_pipeline should finish without raising
        with patch(
            "src.audio.long_audio_splitter.probe_audio_media",
            return_value=MagicMock(duration_sec=12),
        ):
            await run_pipeline(input_dir, output_dir, log_file)

        # Verify that append_hash was NOT called because it failed
        mock_append_hash.assert_not_called()
