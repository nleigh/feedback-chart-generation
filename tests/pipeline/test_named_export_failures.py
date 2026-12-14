from __future__ import annotations

import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.package_fixtures import wav_bytes
from src.models.metadata import SongMetadata
from src.pipeline import orchestrator


class TestNamedExports:
    @pytest.fixture
    def pipeline(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        source = tmp_path / "source.wav"
        source.write_bytes(wav_bytes())
        destination = tmp_path / "output"
        destination.mkdir()
        metadata = SongMetadata(
            title="Song", artist="Artist", album="Album", year=2026, tempo=120
        )
        monkeypatch.setattr(
            orchestrator,
            "route_audio",
            AsyncMock(
                return_value={
                    "guitar_logits": None,
                    "metadata": metadata,
                    "stems": {"guitar": str(source)},
                }
            ),
        )
        monkeypatch.setattr(
            orchestrator, "extract_notes_from_logits", lambda *a, **k: []
        )
        monkeypatch.setattr("src.audio.probe.probe_audio_duration", lambda *a: 1.0)
        monkeypatch.setattr(orchestrator, "_checkpoint_provenance", lambda *a: None)
        return source, destination

    @pytest.mark.asyncio
    @pytest.mark.parametrize("existing", [False, True])
    async def test_compatibility_failure_is_an_error_and_preserves_old_output(
        self, pipeline, monkeypatch: pytest.MonkeyPatch, existing: bool
    ) -> None:
        source, destination = pipeline
        sloppak = destination / "Artist - Song.sloppak"
        if existing:
            sloppak.write_bytes(b"previous compatible artifact")
        failure = RuntimeError("ffmpeg transcode failed")
        monkeypatch.setattr(
            "src.packaging.sloppak_compat.build_compatible_sloppak",
            MagicMock(side_effect=failure),
        )
        progress = AsyncMock()
        with pytest.raises(RuntimeError, match="Requested compatible Sloppak") as error:
            await orchestrator.process_single_audio_file(
                str(source),
                str(destination),
                gpu_worker=MagicMock(),
                gemma_enabled=False,
                export_named_packages=True,
                progress_callback=progress,
            )
        assert error.value.__cause__ is failure
        if existing:
            assert sloppak.read_bytes() == b"previous compatible artifact"
        else:
            assert not sloppak.exists()
        events = [call.args[0] for call in progress.await_args_list]
        assert "audio_error" in events
        assert "audio_complete" not in events
        assert zipfile.is_zipfile(destination / "Artist - Song.feedpak")

    @pytest.mark.asyncio
    async def test_named_feedpak_commit_failure_preserves_previous_artifact(
        self, pipeline, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source, destination = pipeline
        named = destination / "Artist - Song.feedpak"
        named.write_bytes(b"previous feedpak")
        import os

        replace = os.replace

        def fail_named(src, dst):
            if Path(dst) == named:
                raise OSError("named publication failed")
            return replace(src, dst)

        monkeypatch.setattr("src.packaging.zipper.os.replace", fail_named)
        compat = MagicMock()
        monkeypatch.setattr(
            "src.packaging.sloppak_compat.build_compatible_sloppak", compat
        )
        progress = AsyncMock()
        with pytest.raises(OSError, match="named publication failed"):
            await orchestrator.process_single_audio_file(
                str(source),
                str(destination),
                gpu_worker=MagicMock(),
                gemma_enabled=False,
                export_named_packages=True,
                progress_callback=progress,
            )
        assert named.read_bytes() == b"previous feedpak"
        assert list(destination.glob(".*.tmp")) == []
        compat.assert_not_called()
        assert "audio_complete" not in [c.args[0] for c in progress.await_args_list]
