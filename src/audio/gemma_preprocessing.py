from __future__ import annotations

from pathlib import Path
import hashlib
import io
import math
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

GEMMA_SAMPLE_RATE = 16_000
GEMMA_MAX_SECONDS = 30.0
MAX_TRAINING_AUDIO_BYTES = 64 * 1024 * 1024
MAX_DECODED_TRAINING_SAMPLES = 32_000_000
TRAINING_AUDIO_CONTRACT_VERSION = "gemma-verified-audio-window-v1"
PREPROCESSING_CONTRACT_VERSION = "gemma-mono-16khz-untruncated-v1"


def prepare_gemma_audio(
    audio: np.ndarray,
    source_rate: int,
    max_seconds: float = GEMMA_MAX_SECONDS,
) -> np.ndarray:
    """Prepare a finite frames-by-channels window without silently cropping it."""
    validate_training_audio_parameters(GEMMA_SAMPLE_RATE, max_seconds)
    if (
        isinstance(source_rate, bool)
        or not isinstance(source_rate, int)
        or not 0 < source_rate <= 192_000
    ):
        raise ValueError("Audio source_rate must be an integer in (0, 192000]")
    audio = np.asarray(audio)
    if (
        audio.ndim != 2
        or not 0 < audio.shape[1] <= 8
        or audio.shape[0] == 0
        or audio.size > MAX_DECODED_TRAINING_SAMPLES
        or not np.issubdtype(audio.dtype, np.floating)
        or not np.isfinite(audio).all()
    ):
        raise ValueError("Audio must be a nonempty finite floating-point window")
    if audio.shape[0] / source_rate > max_seconds:
        raise ValueError("Audio exceeds max_seconds; supply an aligned crop")
    mono = audio.astype(np.float64).mean(axis=1)
    if source_rate != GEMMA_SAMPLE_RATE:
        mono = resample_poly(mono, GEMMA_SAMPLE_RATE, source_rate)
    if not np.isfinite(mono).all():
        raise ValueError("Prepared audio must be finite")
    peak = float(np.abs(mono).max())
    if peak > 1.0:
        mono = mono / peak
    return np.asarray(mono, dtype=np.float32)


def validate_training_audio_parameters(sample_rate: int, max_seconds: float) -> None:
    """Require the native Gemma sample rate and a bounded positive window."""
    if (
        isinstance(sample_rate, bool)
        or not isinstance(sample_rate, int)
        or sample_rate != GEMMA_SAMPLE_RATE
    ):
        raise ValueError("Gemma training sample_rate must be 16000")
    if (
        isinstance(max_seconds, bool)
        or not isinstance(max_seconds, (int, float))
        or not math.isfinite(max_seconds)
        or not 0 < max_seconds <= GEMMA_MAX_SECONDS
    ):
        raise ValueError("Training max_seconds must be finite and in (0, 30]")


def load_gemma_training_audio(
    path: str | Path,
    expected_sha256: str | None,
    sample_rate: int = GEMMA_SAMPLE_RATE,
    max_seconds: float = GEMMA_MAX_SECONDS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode one bounded byte snapshot without truncating training audio.

    Args:
        path: Source recording window.
        expected_sha256: Expected file identity, or None for unchecked diagnostics.
        sample_rate: Native Gemma sample rate, 16000 Hz.
        max_seconds: Maximum accepted source duration, at most 30 seconds.

    Returns:
        Mono samples and exact source/window identity evidence.

    Raises:
        ValueError: Identity, timing, content or resource bounds are invalid.
    """
    validate_training_audio_parameters(sample_rate, max_seconds)
    with Path(path).open("rb") as handle:
        payload = handle.read(MAX_TRAINING_AUDIO_BYTES + 1)
    if not payload or len(payload) > MAX_TRAINING_AUDIO_BYTES:
        raise ValueError("Training audio exceeds byte bounds or is empty")
    digest = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256.lower():
        raise ValueError("Checksum mismatch for training audio snapshot")
    with sf.SoundFile(io.BytesIO(payload)) as source:
        frames, rate, channels = len(source), source.samplerate, source.channels
        if frames <= 0 or not 0 < rate <= 192_000 or not 0 < channels <= 8:
            raise ValueError("Training audio must contain a nonempty recording")
        duration = frames / rate
        if duration > max_seconds:
            raise ValueError(
                "Training audio exceeds max_seconds; supply an aligned crop"
            )
        if frames * channels > MAX_DECODED_TRAINING_SAMPLES:
            raise ValueError("Training audio exceeds decoded sample bounds")
        audio = source.read(frames, dtype="float32", always_2d=True)
        if audio.shape != (frames, channels) or not np.isfinite(audio).all():
            raise ValueError("Training audio is truncated or nonfinite")
    result = prepare_gemma_audio(audio, rate, max_seconds)
    return result, {
        "contract_version": TRAINING_AUDIO_CONTRACT_VERSION,
        "preprocessing_contract_version": PREPROCESSING_CONTRACT_VERSION,
        "source_sha256": digest,
        "checksum_verified": expected_sha256 is not None,
        "source_frames": frames,
        "source_sample_rate": rate,
        "source_channels": channels,
        "source_duration_seconds": duration,
        "prepared_frames": result.size,
        "prepared_sample_rate": sample_rate,
        "prepared_duration_seconds": result.size / sample_rate,
        "quality_qualified": False,
    }


def load_gemma_audio(
    path: str | Path,
    sample_rate: int = GEMMA_SAMPLE_RATE,
    max_seconds: float = GEMMA_MAX_SECONDS,
) -> np.ndarray:
    """Load a bounded finite window using the training preprocessing contract."""
    audio, _ = load_gemma_training_audio(path, None, sample_rate, max_seconds)
    return audio
