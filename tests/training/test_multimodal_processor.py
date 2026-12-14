from __future__ import annotations

import numpy as np
import pytest
import torch

from src.training.multimodal_processor import (
    GemmaMultimodalProcessor,
    process_audio_tensor,
    process_heatmap_tensor,
)


class TestProcessAudioTensor:
    """Tests for process_audio_tensor function."""

    def test_process_audio_numpy_1d(self) -> None:
        audio = np.random.randn(16000).astype(np.float32)
        tensor = process_audio_tensor(audio, sampling_rate=16000)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.float32
        assert tensor.shape == (1, 16000)

    def test_process_audio_torch_2d(self) -> None:
        audio = torch.randn(2, 8000)
        tensor = process_audio_tensor(audio, sampling_rate=16000)
        assert tensor.shape == (2, 8000)

    def test_process_audio_target_length_padding_and_truncation(self) -> None:
        short_audio = np.zeros(100, dtype=np.float32)
        padded = process_audio_tensor(short_audio, target_length=200)
        assert padded.shape == (1, 200)

        long_audio = np.zeros(300, dtype=np.float32)
        truncated = process_audio_tensor(long_audio, target_length=200)
        assert truncated.shape == (1, 200)

    def test_process_audio_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="sampling_rate must be greater than 0"):
            process_audio_tensor(np.zeros(10), sampling_rate=0)

        with pytest.raises(ValueError, match="target_length must be greater than 0"):
            process_audio_tensor(np.zeros(10), target_length=0)

        with pytest.raises(TypeError, match="Unsupported audio type"):
            process_audio_tensor([1.0, 2.0])  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="Audio tensor must be 1D or 2D"):
            process_audio_tensor(torch.zeros(1, 2, 3))


class TestProcessHeatmapTensor:
    """Tests for process_heatmap_tensor function."""

    def test_process_heatmap_3d(self) -> None:
        frames, strings, frets = 50, 6, 20
        heatmap = np.random.randn(frames, strings, frets).astype(np.float32)
        tensor = process_heatmap_tensor(heatmap, target_channels=1)
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.float32
        assert tensor.shape == (1, 120, 50)

    def test_process_heatmap_3d_multi_channel(self) -> None:
        heatmap = np.random.randn(30, 6, 20).astype(np.float32)
        tensor = process_heatmap_tensor(heatmap, target_channels=3)
        assert tensor.shape == (3, 120, 30)

    def test_process_heatmap_4d_batch(self) -> None:
        batch_heatmap = np.random.randn(4, 50, 6, 20).astype(np.float32)
        tensor = process_heatmap_tensor(batch_heatmap, target_channels=1)
        assert tensor.shape == (4, 1, 120, 50)

    def test_process_heatmap_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="target_channels must be greater than 0"):
            process_heatmap_tensor(np.zeros((10, 6, 20)), target_channels=0)

        with pytest.raises(TypeError, match="Unsupported heatmap type"):
            process_heatmap_tensor("invalid")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="Heatmap tensor must be 3D or 4D"):
            process_heatmap_tensor(np.zeros((6, 20)))

        with pytest.raises(ValueError, match="Heatmap tensor must be 3D or 4D"):
            process_heatmap_tensor(np.zeros((1, 2, 3, 4, 5)))

        with pytest.raises(ValueError, match="Expected heatmap shape"):
            process_heatmap_tensor(np.zeros((10, 5, 20)))

        with pytest.raises(ValueError, match="Expected heatmap shape"):
            process_heatmap_tensor(np.zeros((1, 10, 6, 25)))


class TestGemmaMultimodalProcessor:
    """Tests for GemmaMultimodalProcessor class."""

    def test_processor_end_to_end(self) -> None:
        processor = GemmaMultimodalProcessor(
            sampling_rate=16000,
            audio_target_length=16000,
            vision_channels=1,
        )
        audio = np.random.randn(8000).astype(np.float32)
        heatmap = np.random.randn(100, 6, 20).astype(np.float32)

        output = processor.process(audio, heatmap, text_prompt="Transcribe guitar tab")
        assert "input_audio" in output
        assert "pixel_values" in output
        assert output["sampling_rate"] == 16000
        assert output["text_prompt"] == "Transcribe guitar tab"

        assert isinstance(output["input_audio"], torch.Tensor)
        assert isinstance(output["pixel_values"], torch.Tensor)
        assert output["input_audio"].shape == (1, 16000)
        assert output["pixel_values"].shape == (1, 120, 100)
