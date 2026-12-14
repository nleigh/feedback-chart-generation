from __future__ import annotations

# ruff: noqa: E402
import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

pytest.importorskip("soundfile")

from src.ml.demucs_runner import STEM_NAMES, separate_stems

_SAMPLE_RATE = 44100
_AUDIO_LENGTH = 1000
_NUM_STEMS = 6
_CHANNELS = 2


def _make_audio_data(channels: int = _CHANNELS) -> np.ndarray:
    """Return a numpy audio array of shape (length, channels)."""
    if channels == 1:
        return np.zeros((_AUDIO_LENGTH,), dtype=np.float32)
    return np.zeros((_AUDIO_LENGTH, channels), dtype=np.float32)


def _make_sources() -> torch.Tensor:
    """Return a sources tensor of shape (batch, stems, channels, length)."""
    return torch.zeros(1, _NUM_STEMS, _CHANNELS, _AUDIO_LENGTH)


def _make_model(name: str) -> MagicMock:
    """Return the six-source model's declared audio metadata."""
    return MagicMock(samplerate=44100, audio_channels=2, sources=list(STEM_NAMES))


class TestSeparateStems:
    """Validation suite for the Demucs Python API integration."""

    @pytest.fixture(autouse=True)
    def cpu_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep inference doubles and inputs on CPU regardless of host GPU state."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    @patch("soundfile.write")
    @patch("src.ml.demucs_runner.read_audio_bounded")
    @patch("src.ml.demucs_runner.apply_model")
    @patch("src.ml.demucs_runner.get_model", side_effect=_make_model)
    @patch("src.ml.demucs_runner._model", None)
    def test_returns_six_stem_paths(
        self,
        mock_get_model: MagicMock,
        mock_apply_model: MagicMock,
        mock_read: MagicMock,
        mock_write: MagicMock,
    ) -> None:
        mock_read.return_value = (_make_audio_data(), _SAMPLE_RATE)
        mock_apply_model.return_value = _make_sources()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_path = f.name

        try:
            result = separate_stems(audio_path)
        finally:
            os.unlink(audio_path)

        assert len(result) == 7
        assert "backing" in result
        for stem_name in STEM_NAMES:
            assert stem_name in result
            assert os.path.isabs(result[stem_name])

    @patch("soundfile.write")
    @patch("src.ml.demucs_runner.read_audio_bounded")
    @patch("src.ml.demucs_runner.apply_model")
    @patch("src.ml.demucs_runner.get_model", side_effect=_make_model)
    @patch("src.ml.demucs_runner._model", None)
    def test_loads_correct_model(
        self,
        mock_get_model: MagicMock,
        mock_apply_model: MagicMock,
        mock_read: MagicMock,
        mock_write: MagicMock,
    ) -> None:
        mock_read.return_value = (_make_audio_data(), _SAMPLE_RATE)
        mock_apply_model.return_value = _make_sources()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_path = f.name

        try:
            separate_stems(audio_path)
        finally:
            os.unlink(audio_path)

        mock_get_model.assert_called_once_with("htdemucs_6s")

    @patch("soundfile.write")
    @patch("src.ml.demucs_runner.read_audio_bounded")
    @patch("src.ml.demucs_runner.apply_model")
    @patch("src.ml.demucs_runner.get_model", side_effect=_make_model)
    @patch("src.ml.demucs_runner._model", None)
    def test_apply_model_called_with_shifts_1(
        self,
        mock_get_model: MagicMock,
        mock_apply_model: MagicMock,
        mock_read: MagicMock,
        mock_write: MagicMock,
    ) -> None:
        mock_read.return_value = (_make_audio_data(), _SAMPLE_RATE)
        mock_apply_model.return_value = _make_sources()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_path = f.name

        try:
            separate_stems(audio_path)
        finally:
            os.unlink(audio_path)

        mock_apply_model.assert_called_once()
        assert mock_apply_model.call_args[1].get("shifts") == 1

    @patch("soundfile.write")
    @patch("src.ml.demucs_runner.read_audio_bounded")
    @patch("src.ml.demucs_runner.apply_model")
    @patch("src.ml.demucs_runner.get_model", side_effect=_make_model)
    @patch("src.ml.demucs_runner._model", None)
    def test_stems_saved_with_soundfile(
        self,
        mock_get_model: MagicMock,
        mock_apply_model: MagicMock,
        mock_read: MagicMock,
        mock_write: MagicMock,
    ) -> None:
        mock_read.return_value = (_make_audio_data(), _SAMPLE_RATE)
        mock_apply_model.return_value = _make_sources()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_path = f.name

        try:
            separate_stems(audio_path)
        finally:
            os.unlink(audio_path)

        assert mock_write.call_count == 7

    def test_create_backing_stem(self) -> None:
        from src.ml.demucs_runner import create_backing_stem

        stems = {
            "drums": np.ones((2, 100), dtype=np.float32) * 0.1,
            "bass": np.ones((2, 100), dtype=np.float32) * 0.1,
            "guitar": np.ones((2, 100), dtype=np.float32) * 0.5,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "backing.wav")
            result_path = create_backing_stem(
                stems, 44100, out_path, lead_stem="guitar"
            )
            assert os.path.exists(result_path)

    @patch("soundfile.write")
    @patch("src.ml.demucs_runner.read_audio_bounded")
    @patch("src.ml.demucs_runner.apply_model")
    @patch("src.ml.demucs_runner.get_model", side_effect=_make_model)
    @patch("src.ml.demucs_runner._model", None)
    def test_stem_output_paths_are_absolute(
        self,
        mock_get_model: MagicMock,
        mock_apply_model: MagicMock,
        mock_read: MagicMock,
        mock_write: MagicMock,
    ) -> None:
        mock_read.return_value = (_make_audio_data(), _SAMPLE_RATE)
        mock_apply_model.return_value = _make_sources()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_path = f.name

        try:
            result = separate_stems(audio_path)
        finally:
            os.unlink(audio_path)

        for stem_path in result.values():
            assert os.path.isabs(stem_path)

    @patch("soundfile.write")
    @patch("src.ml.demucs_runner.read_audio_bounded")
    @patch("src.ml.demucs_runner.apply_model")
    @patch("src.ml.demucs_runner.get_model", side_effect=_make_model)
    @patch("src.ml.demucs_runner._model", None)
    def test_stem_files_end_with_wav(
        self,
        mock_get_model: MagicMock,
        mock_apply_model: MagicMock,
        mock_read: MagicMock,
        mock_write: MagicMock,
    ) -> None:
        mock_read.return_value = (_make_audio_data(), _SAMPLE_RATE)
        mock_apply_model.return_value = _make_sources()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_path = f.name

        try:
            result = separate_stems(audio_path)
        finally:
            os.unlink(audio_path)

        for stem_path in result.values():
            assert stem_path.endswith(".wav")

    @patch("soundfile.write")
    @patch("src.ml.demucs_runner.read_audio_bounded")
    @patch("src.ml.demucs_runner.apply_model")
    @patch("src.ml.demucs_runner.get_model", side_effect=_make_model)
    @patch("src.ml.demucs_runner._model", None)
    def test_mono_input_upmixed_to_stereo(
        self,
        mock_get_model: MagicMock,
        mock_apply_model: MagicMock,
        mock_read: MagicMock,
        mock_write: MagicMock,
    ) -> None:
        """Mono audio must be upmixed to stereo before apply_model is called."""
        mock_read.return_value = (_make_audio_data(channels=1), _SAMPLE_RATE)
        mock_apply_model.return_value = _make_sources()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_path = f.name

        try:
            separate_stems(audio_path)
        finally:
            os.unlink(audio_path)

        # The waveform passed to apply_model must have shape (1, 2, length)
        passed_waveform = mock_apply_model.call_args[0][1]
        assert passed_waveform.shape == (1, _CHANNELS, _AUDIO_LENGTH)

    @patch("soundfile.write")
    @patch("src.ml.demucs_runner.read_audio_bounded")
    @patch("src.ml.demucs_runner.apply_model")
    @patch("src.ml.demucs_runner.get_model", side_effect=_make_model)
    @patch("src.ml.demucs_runner._model", None)
    def test_stereo_input_passed_with_batch_dim(
        self,
        mock_get_model: MagicMock,
        mock_apply_model: MagicMock,
        mock_read: MagicMock,
        mock_write: MagicMock,
    ) -> None:
        """Stereo audio must be passed to apply_model with an explicit batch dim."""
        mock_read.return_value = (_make_audio_data(channels=2), _SAMPLE_RATE)
        mock_apply_model.return_value = _make_sources()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            audio_path = f.name

        try:
            separate_stems(audio_path)
        finally:
            os.unlink(audio_path)

        passed_waveform = mock_apply_model.call_args[0][1]
        assert passed_waveform.shape == (1, _CHANNELS, _AUDIO_LENGTH)
