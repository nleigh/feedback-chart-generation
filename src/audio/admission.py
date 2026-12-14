from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


class AudioAdmissionError(ValueError):
    """Reject unsupported metadata or decoded content before model admission."""


@dataclass(frozen=True)
class AudioLimits:
    """Bound one float32 waveform, independently of model activation memory."""

    max_frames: int = 100_000_000
    max_sample_rate: int = 192_000
    max_channels: int = 2
    max_duration_seconds: int = 3600
    max_decoded_bytes: int = 512 * 1024 * 1024

    def __post_init__(self) -> None:
        for value in vars(self).values():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Audio limits must be positive integers")

    def validate(self, frames: int, sample_rate: int, channels: int) -> None:
        """Check metadata using integer arithmetic before decoded allocation."""
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (frames, sample_rate, channels)
        ):
            raise AudioAdmissionError("Audio metadata must use integer dimensions")
        if not 0 <= frames <= self.max_frames:
            raise AudioAdmissionError("Audio frame limit exceeded")
        if not 1 <= sample_rate <= self.max_sample_rate:
            raise AudioAdmissionError("Audio sample-rate limit exceeded")
        if not 1 <= channels <= self.max_channels:
            raise AudioAdmissionError("Audio channel limit exceeded")
        if frames > sample_rate * self.max_duration_seconds:
            raise AudioAdmissionError("Audio duration limit exceeded")
        if frames * channels * 4 > self.max_decoded_bytes:
            raise AudioAdmissionError("Audio decoded-byte limit exceeded")


DEFAULT_AUDIO_LIMITS = AudioLimits()
BLOCK_FRAMES = 16384


def bounded_blocks(
    audio: sf.SoundFile, limits: AudioLimits = DEFAULT_AUDIO_LIMITS
) -> Iterator[np.ndarray]:
    """Read bounded float32 blocks and reject count/shape/nonfinite mismatches."""
    limits.validate(audio.frames, audio.samplerate, audio.channels)
    count = 0
    while True:
        requested = min(BLOCK_FRAMES, audio.frames - count + 1)
        block = audio.read(requested, dtype="float32", always_2d=True)
        if (
            block.ndim != 2
            or block.shape[1] != audio.channels
            or len(block) > requested
        ):
            raise AudioAdmissionError("Decoder returned invalid block dimensions")
        if len(block) == 0:
            break
        count += len(block)
        if count > audio.frames or not np.isfinite(block).all():
            raise AudioAdmissionError("Decoded audio disagrees with admitted metadata")
        yield block
    if count != audio.frames:
        raise AudioAdmissionError("Decoded audio ended before its declared frame count")


def read_audio_bounded(
    path: str | Path, limits: AudioLimits = DEFAULT_AUDIO_LIMITS
) -> tuple[np.ndarray, int]:
    """Admit metadata before allocating one bounded mono/stereo waveform."""
    with sf.SoundFile(path) as audio:
        limits.validate(audio.frames, audio.samplerate, audio.channels)
        waveform = np.empty((audio.frames, audio.channels), dtype=np.float32)
        offset = 0
        for block in bounded_blocks(audio, limits):
            waveform[offset : offset + len(block)] = block
            offset += len(block)
        return waveform, audio.samplerate
