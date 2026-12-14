from __future__ import annotations

from src.audio.admission import bounded_blocks

SILENT_STEM_RMS_THRESHOLD = 0.001


def probe_audio_duration(audio_path: str) -> float:
    """Return the duration of an audio file in seconds without decoding it.

    Reads only the file header via soundfile. Returns 0.0 when the file
    cannot be probed so callers can fall back to a zero duration.
    """
    try:
        import soundfile as sf

        with sf.SoundFile(audio_path) as handle:
            if handle.samplerate > 0:
                return float(handle.frames) / float(handle.samplerate)
    except Exception:
        pass
    return 0.0


def probe_audio_rms(audio_path: str) -> float:
    """Return the overall RMS level of an audio file in linear amplitude.

    Returns 0.0 when the file cannot be decoded so callers treat it as
    silent rather than failing the pipeline.
    """
    try:
        return _bounded_rms(audio_path)
    except Exception:
        return 0.0


def _bounded_rms(audio_path: str) -> float:
    import math
    import numpy as np
    import soundfile as sf

    total = 0.0
    samples = 0
    with sf.SoundFile(audio_path) as audio:
        for block in bounded_blocks(audio):
            total += float(np.square(block, dtype=np.float64).sum())
            samples += block.size
    return math.sqrt(total / samples) if samples else 0.0


def is_silent_stem(
    audio_path: str, threshold: float = SILENT_STEM_RMS_THRESHOLD
) -> bool:
    """Return True when a stem file exists and its RMS sits below threshold.

    Missing or unreadable files return False so packaging keeps them instead
    of dropping content it cannot judge.
    """
    from pathlib import Path

    if not Path(audio_path).is_file():
        return False
    try:
        return _bounded_rms(audio_path) < threshold
    except Exception:
        return False
