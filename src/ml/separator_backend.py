from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf


class SeparatorBackend(Protocol):
    """Synchronous local separator owned by the serialized GPU worker.

    Implementations must not detach inference into an unowned process or thread.
    Return seven distinct WAV files, retaining them for downstream consumers.
    Release must be idempotent and also handle partially initialized models.
    """

    def separate(self, audio_path: str) -> dict[str, str]:
        """Return drums, bass, vocals, other, guitar, piano and backing files."""
        ...

    def release(self) -> None:
        """Finish owned inference and offload/release this backend's model."""
        ...


def validate_separator_outputs(audio_path: str, stems: dict[str, str]) -> None:
    """Reject incompatible challenger files before downstream transcription.

    Checks finite stereo 44.1 kHz WAV samples and duration to one output sample.
    Semantic stem correctness and constant time shifts require reference tests.
    """
    names = {"drums", "bass", "vocals", "other", "guitar", "piano", "backing"}
    if set(stems) != names:
        raise ValueError("Separator requires all six sources and backing.")
    paths = [Path(value).resolve() for value in stems.values()]
    if len(set(paths)) != len(names) or Path(audio_path).resolve() in paths:
        raise ValueError(
            "Separator outputs must be distinct from each other and input."
        )
    source = sf.info(audio_path)
    if source.frames < 2 or source.samplerate <= 0:
        raise ValueError("Separator input must contain at least two samples.")
    expected = source.frames * 44100 / source.samplerate
    lengths = set()
    for path in paths:
        with sf.SoundFile(path) as handle:
            if (
                handle.format not in {"WAV", "WAVEX", "RF64"}
                or handle.channels != 2
                or handle.samplerate != 44100
                or handle.frames < 2
                or not math.isclose(handle.frames, expected, rel_tol=0, abs_tol=1)
            ):
                raise ValueError(
                    "Separator output violates the stereo 44.1 kHz contract."
                )
            lengths.add(handle.frames)
            for block in handle.blocks(blocksize=65536, dtype="float32"):
                if not np.isfinite(block).all():
                    raise ValueError("Separator output contains nonfinite samples.")
    if len(lengths) != 1:
        raise ValueError("Separator output lengths differ.")
