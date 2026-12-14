from __future__ import annotations

from unittest.mock import AsyncMock, patch
import pytest

from src.main import main


@pytest.fixture(autouse=True)
def cli_checkpoint(tmp_path, monkeypatch):
    """Mock admission for dispatch tests; contract gates have separate coverage."""
    from src.models.checkpoints import require_crnn_checkpoint

    monkeypatch.setattr("src.main.require_crnn_checkpoint", require_crnn_checkpoint)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dummy.ckpt").write_bytes(b"mocked inference fixture")


def test_missing_checkpoint_rejected_before_dispatch(tmp_path, capsys):
    with patch("src.main.process_single_audio_file", new_callable=AsyncMock) as process:
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    "--audio",
                    "song.wav",
                    "--output_dir",
                    str(tmp_path),
                    "--crnn_checkpoint_path",
                    "absent.pt",
                ]
            )
        assert exc.value.code == 2
        assert "Configured CRNN checkpoint is not a file" in capsys.readouterr().err
        process.assert_not_called()


def test_main_cli_requires_source(monkeypatch, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--output_dir", "data/output", "--crnn_checkpoint_path", "dummy.ckpt"])
    assert exc.value.code != 0


@patch("src.main.process_single_audio_file", new_callable=AsyncMock)
def test_main_cli_audio_dispatch(mock_process, tmp_path) -> None:
    mock_process.return_value = str(tmp_path / "out.feedpak")
    main(
        [
            "--audio",
            "song.mp3",
            "--output_dir",
            str(tmp_path),
            "--crnn_checkpoint_path",
            "dummy.ckpt",
            "--named_output",
        ]
    )
    mock_process.assert_awaited_once_with(
        audio_path="song.mp3",
        output_dir=str(tmp_path),
        crnn_checkpoint_path="dummy.ckpt",
        export_named_packages=True,
        gemma_enabled=True,
        gemma_base_url=None,
        gemma_model="google/gemma-4-12b-it",
    )


@patch("src.main.process_single_audio_file", new_callable=AsyncMock)
def test_main_cli_custom_gemma_flags(mock_process, tmp_path) -> None:
    mock_process.return_value = str(tmp_path / "out.feedpak")
    main(
        [
            "--audio",
            "song.mp3",
            "--output_dir",
            str(tmp_path),
            "--crnn_checkpoint_path",
            "dummy.ckpt",
            "--no-gemma",
        ]
    )
    mock_process.assert_awaited_once_with(
        audio_path="song.mp3",
        output_dir=str(tmp_path),
        crnn_checkpoint_path="dummy.ckpt",
        export_named_packages=False,
        gemma_enabled=False,
        gemma_base_url=None,
        gemma_model="google/gemma-4-12b-it",
    )
