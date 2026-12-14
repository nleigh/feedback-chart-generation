"""Describe submitted audio without treating model responses as hearing evidence."""

from __future__ import annotations

import hashlib
import io
from typing import Any
import wave

import numpy as np

from src.audio.gemma_preprocessing import GEMMA_SAMPLE_RATE


def prepared_audio_wav(samples: np.ndarray) -> bytes:
    """Serialize bounded mono prepared samples as deterministic 16 kHz PCM16."""
    samples = np.asarray(samples)
    if (
        samples.ndim != 1
        or not 0 < samples.size <= GEMMA_SAMPLE_RATE * 30
        or not np.issubdtype(samples.dtype, np.floating)
        or not np.isfinite(samples).all()
        or (np.abs(samples) > 1).any()
    ):
        raise ValueError("Prepared audio must be finite mono samples in [-1, 1]")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, GEMMA_SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes((samples * 32767.0).astype("<i2").tobytes())
    return buffer.getvalue()


def audio_submission_evidence(wav_bytes: bytes) -> dict[str, Any]:
    """Identify a PCM WAV submission; reception and musical quality stay unverified."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as source:
        frames = source.getnframes()
        rate = source.getframerate()
        channels = source.getnchannels()
        width = source.getsampwidth()
        if frames <= 0 or rate <= 0:
            raise ValueError("Audio submission must contain samples")
        if len(source.readframes(frames)) != frames * channels * width:
            raise ValueError("Audio submission contains truncated PCM data")
    return {
        "contract_version": "gemma-audio-submission-v1",
        "wav_sha256": hashlib.sha256(wav_bytes).hexdigest(),
        "sample_rate": rate,
        "channels": channels,
        "sample_width_bytes": width,
        "frames": frames,
        "duration_seconds": frames / rate,
        "submission_status": "prepared",
        "reception_status": "unverified",
        "musical_quality_verified": False,
    }
