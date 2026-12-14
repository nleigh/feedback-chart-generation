from __future__ import annotations

import gc
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import torch
from src.audio.admission import DEFAULT_AUDIO_LIMITS, read_audio_bounded
from demucs.apply import apply_model
from demucs.audio import convert_audio
from demucs.pretrained import get_model

STEM_NAMES = [
    "drums",
    "bass",
    "other",
    "vocals",
    "guitar",
    "piano",
]

_model = None
_device: torch.device | None = None

_init_lock = threading.RLock()


def separate_stems(
    audio_path: str, *, output_dir: Path | None = None
) -> dict[str, str]:
    """Separate an audio file into six stems using Demucs htdemucs_6s.

    Converts mono/stereo input to the loaded model's rate and channels,
    applies Demucs reference normalization, and restores scale after inference.
    Stem names follow the loaded model. Outputs are float32 WAVs at its rate;
    the non-guitar backing mix retains the existing -1 dBFS peak target.

    Args:
        audio_path: Path to a nonempty, finite mono or stereo audio file.
        output_dir: Optional destination for the six stems and backing WAV.

    Returns:
        Absolute WAV paths keyed by stem name, including ``backing``.

    Raises:
        ValueError: Input audio or model metadata is unsupported.
        RuntimeError: Inference returns invalid shape or nonfinite samples.
    """
    with _init_lock:
        return _separate_stems(audio_path, output_dir=output_dir)


def unload_model() -> None:
    """Release the cached Demucs model after any active separation finishes.

    Moves parameters to CPU before dropping references so retained exception
    tracebacks cannot keep this model's CUDA parameters resident. Cleanup touches
    only this Python process; it does not stop external GPU services.
    """
    global _model, _device
    with _init_lock:
        if _model is None:
            _device = None
            return
        used_cuda = _device is not None and _device.type == "cuda"
        _model.to("cpu")
        _model = None
        _device = None
        gc.collect()
        if used_cuda:
            torch.cuda.empty_cache()


def _separate_stems(audio_path: str, *, output_dir: Path | None) -> dict[str, str]:
    global _model, _device

    audio_path = os.path.abspath(audio_path)
    import soundfile as sf

    data, sample_rate = read_audio_bounded(audio_path)
    if data.ndim == 1:
        data = data[:, None]
    if (
        data.ndim != 2
        or data.shape[0] < 2
        or data.shape[1] not in (1, 2)
        or sample_rate <= 0
        or not np.isfinite(data).all()
    ):
        raise ValueError("Demucs requires finite mono/stereo audio with >= 2 samples.")

    if _model is None:
        with _init_lock:
            if _model is None:
                _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = get_model("htdemucs_6s")
                model.eval()
                model.to(_device)
                _model = model

    model_rate = _model.samplerate
    model_channels = _model.audio_channels
    source_names = list(_model.sources)
    if (
        not isinstance(model_rate, int)
        or model_rate <= 0
        or model_channels not in (1, 2)
        or len(source_names) != len(STEM_NAMES)
        or set(source_names) != set(STEM_NAMES)
    ):
        raise ValueError(
            "Unsupported Demucs sample rate, channels or six-stem metadata."
        )

    converter = cast(
        Callable[[torch.Tensor, int, int, int], torch.Tensor], convert_audio
    )
    converted_frames = (len(data) * model_rate + sample_rate - 1) // sample_rate
    DEFAULT_AUDIO_LIMITS.validate(converted_frames, model_rate, model_channels)
    waveform = converter(
        torch.from_numpy(data).t(), sample_rate, model_rate, model_channels
    ).to(_device)
    if waveform.shape[-1] < 2 or not torch.isfinite(waveform).all():
        raise ValueError("Audio is too short or nonfinite after Demucs conversion.")
    reference = waveform.mean(dim=0)
    mean = reference.mean()
    scale = reference.std()
    if scale == 0:
        scale = torch.ones_like(scale)
    waveform = (waveform - mean) / scale
    if not torch.isfinite(waveform).all():
        raise ValueError("Audio cannot be normalized to finite Demucs input.")

    with torch.no_grad():
        sources = apply_model(_model, waveform[None], shifts=1, device=_device)
        expected_shape = (1, len(source_names), model_channels, waveform.shape[-1])
        if tuple(sources.shape) != expected_shape:
            raise RuntimeError(f"Demucs output shape must be {expected_shape}.")
        sources = sources * scale + mean
        if not torch.isfinite(sources).all():
            raise RuntimeError("Demucs returned nonfinite stem audio.")

    stem_dir = str(
        output_dir or Path(audio_path).with_name(f"{Path(audio_path).stem}_stems")
    )
    os.makedirs(stem_dir, exist_ok=True)

    result: dict[str, str] = {}
    backing_tensor = torch.zeros_like(sources[0, 0])

    for idx, stem_name in enumerate(source_names):
        stem_tensor = sources[0, idx]
        if stem_name != "guitar":
            backing_tensor += stem_tensor

        stem_path = os.path.join(stem_dir, f"{stem_name}.wav")
        sf.write(stem_path, stem_tensor.t().cpu().numpy(), model_rate, subtype="FLOAT")
        result[stem_name] = os.path.abspath(stem_path)

    max_val = float(torch.max(torch.abs(backing_tensor)).item())
    target_amp = 10.0 ** (-1.0 / 20.0)
    if max_val > 0:
        backing_tensor = backing_tensor * (target_amp / max_val)

    backing_path = os.path.join(stem_dir, "backing.wav")
    sf.write(
        backing_path, backing_tensor.t().cpu().numpy(), model_rate, subtype="FLOAT"
    )
    result["backing"] = os.path.abspath(backing_path)

    return result


def create_backing_stem(
    stems: dict[str, torch.Tensor | np.ndarray],
    sample_rate: int,
    output_path: str,
    lead_stem: str = "guitar",
    target_dbfs: float = -1.0,
) -> str:
    """Mix non-lead audio stems into a single peak-normalized backing audio file.

    Parameters
    ----------
    stems:
        Dictionary mapping stem names to 2D numpy arrays or PyTorch Tensors (channels, samples).
    sample_rate:
        Audio sampling rate in Hz.
    output_path:
        Destination file path for the backing stem (e.g. backing.ogg or backing.wav).
    lead_stem:
        Name of the lead stem to exclude from the backing mix (default: 'guitar').
    target_dbfs:
        Peak amplitude target in dBFS (default: -1.0 dBFS).

    Returns
    -------
    str
        Absolute path to the created backing audio file.
    """
    import soundfile as sf

    backing_array: np.ndarray | None = None

    for name, data in stems.items():
        if name == lead_stem:
            continue

        if isinstance(data, torch.Tensor):
            arr = data.cpu().numpy()
        else:
            arr = np.asarray(data)

        if backing_array is None:
            backing_array = np.copy(arr)
        else:
            backing_array += arr

    if backing_array is None:
        raise ValueError("No valid stems provided to create backing track.")

    max_val = float(np.max(np.abs(backing_array)))
    target_amp = 10.0 ** (target_dbfs / 20.0)

    if max_val > 0:
        backing_array = backing_array * (target_amp / max_val)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    if backing_array.ndim == 2 and backing_array.shape[0] < backing_array.shape[1]:
        backing_array = backing_array.T

    sf.write(output_path, backing_array, sample_rate)
    return os.path.abspath(output_path)


if __name__ == "__main__":
    separate_stems(sys.argv[1], output_dir=Path(sys.argv[2]))
