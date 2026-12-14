from __future__ import annotations

from typing import Any

import numpy as np
import torch


def process_audio_tensor(
    audio: np.ndarray | torch.Tensor,
    sampling_rate: int = 16000,
    target_length: int | None = None,
) -> torch.Tensor:
    """Format an input audio array or tensor into a float32 PyTorch tensor.

    Converts input audio arrays/tensors into float32 PyTorch tensors and
    handles target length padding or truncation. Note that input audio values
    are not resampled or amplitude-normalized.

    Parameters
    ----------
    audio : np.ndarray | torch.Tensor
        Input raw audio waveform array or tensor (1D or 2D).
    sampling_rate : int, optional
        Audio sampling rate in Hz (default: 16000). Passed to output metadata.
    target_length : int | None, optional
        Target fixed length in samples for padding or truncation.

    Returns
    -------
    torch.Tensor
        Formatted PyTorch float32 audio tensor of shape ``(1, num_samples)`` or
        ``(batch_size, num_samples)``.
    """
    if sampling_rate <= 0:
        msg = "sampling_rate must be greater than 0"
        raise ValueError(msg)

    if isinstance(audio, np.ndarray):
        tensor = torch.from_numpy(audio).to(dtype=torch.float32)
    elif isinstance(audio, torch.Tensor):
        tensor = audio.to(dtype=torch.float32)
    else:
        msg = f"Unsupported audio type: {type(audio)}"
        raise TypeError(msg)

    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim > 2:
        msg = f"Audio tensor must be 1D or 2D, got {tensor.ndim}D"
        raise ValueError(msg)

    if target_length is not None:
        if target_length <= 0:
            msg = "target_length must be greater than 0"
            raise ValueError(msg)

        current_length = tensor.shape[-1]
        if current_length < target_length:
            pad_amount = target_length - current_length
            tensor = torch.nn.functional.pad(tensor, (0, pad_amount))
        elif current_length > target_length:
            tensor = tensor[..., :target_length]

    return tensor


def process_heatmap_tensor(
    heatmap: np.ndarray | torch.Tensor,
    target_channels: int = 1,
) -> torch.Tensor:
    """Format a 3D or 4D CRNN heatmap array/tensor into a HuggingFace Vision format.

    Parameters
    ----------
    heatmap : np.ndarray | torch.Tensor
        CRNN logits or probability heatmap of shape ``(frames, 6, 20)`` or
        ``(batch, frames, 6, 20)``.
    target_channels : int, optional
        Number of output image channels (default: 1).

    Returns
    -------
    torch.Tensor
        Formatted PyTorch float32 vision tensor of shape ``(C, H, W)`` or
        ``(B, C, H, W)`` where H = 120 (6 strings * 20 frets) and W = frames.
    """
    if target_channels <= 0:
        msg = "target_channels must be greater than 0"
        raise ValueError(msg)

    if isinstance(heatmap, np.ndarray):
        tensor = torch.from_numpy(heatmap).to(dtype=torch.float32)
    elif isinstance(heatmap, torch.Tensor):
        tensor = heatmap.to(dtype=torch.float32)
    else:
        msg = f"Unsupported heatmap type: {type(heatmap)}"
        raise TypeError(msg)

    if tensor.ndim == 3:
        frames, strings, frets = tensor.shape
        if strings != 6 or frets != 20:
            msg = f"Expected heatmap shape (frames, 6, 20), got (frames, {strings}, {frets})"
            raise ValueError(msg)
        height = strings * frets
        width = frames
        reshaped = tensor.permute(1, 2, 0).reshape(height, width)
        vision_tensor = reshaped.unsqueeze(0)
        if target_channels > 1:
            vision_tensor = vision_tensor.repeat(target_channels, 1, 1)
        return vision_tensor
    elif tensor.ndim == 4:
        batch, frames, strings, frets = tensor.shape
        if strings != 6 or frets != 20:
            msg = f"Expected heatmap shape (batch, frames, 6, 20), got (batch, frames, {strings}, {frets})"
            raise ValueError(msg)
        height = strings * frets
        width = frames
        reshaped = tensor.permute(0, 2, 3, 1).reshape(batch, height, width)
        vision_tensor = reshaped.unsqueeze(1)
        if target_channels > 1:
            vision_tensor = vision_tensor.repeat(1, target_channels, 1, 1)
        return vision_tensor
    else:
        msg = f"Heatmap tensor must be 3D or 4D, got {tensor.ndim}D"
        raise ValueError(msg)


class GemmaMultimodalProcessor:
    """Multimodal input processor for formatting audio and vision heatmaps for Gemma models."""

    def __init__(
        self,
        sampling_rate: int = 16000,
        audio_target_length: int | None = None,
        vision_channels: int = 1,
    ) -> None:
        """Initialize GemmaMultimodalProcessor parameters.

        Parameters
        ----------
        sampling_rate : int, optional
            Audio sampling rate Hz (default: 16000).
        audio_target_length : int | None, optional
            Target audio length in samples.
        vision_channels : int, optional
            Target image channels for vision heatmaps (default: 1).
        """
        self.sampling_rate = sampling_rate
        self.audio_target_length = audio_target_length
        self.vision_channels = vision_channels

    def process(
        self,
        audio: np.ndarray | torch.Tensor,
        heatmap: np.ndarray | torch.Tensor,
        text_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Process multimodal audio, vision heatmap, and prompt into model inputs.

        Parameters
        ----------
        audio : np.ndarray | torch.Tensor
            Input audio array or tensor.
        heatmap : np.ndarray | torch.Tensor
            Input CRNN heatmap array or tensor.
        text_prompt : str | None, optional
            Optional text prompt string.

        Returns
        -------
        dict[str, Any]
            Dictionary containing processed tensors and metadata matching Gemma multimodal inputs.
        """
        audio_tensor = process_audio_tensor(
            audio,
            sampling_rate=self.sampling_rate,
            target_length=self.audio_target_length,
        )
        pixel_values = process_heatmap_tensor(
            heatmap,
            target_channels=self.vision_channels,
        )

        outputs: dict[str, Any] = {
            "input_audio": audio_tensor,
            "pixel_values": pixel_values,
            "sampling_rate": self.sampling_rate,
        }
        if text_prompt is not None:
            outputs["text_prompt"] = text_prompt

        return outputs
