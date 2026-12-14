"""Apply vocal melody selection and preserve aligned audio for downstream QA."""

from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from src.ml.vocal_melody import (
    arrange_vocal_phrases,
    blend_arrangement_audio,
    vocal_notes_from_frames,
)
from src.ml.vocal_pitch import extract_vocal_frames


def _match_channels(source_2d: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Align a 2D ``(N, C)`` stem to ``target``'s dimensionality without phase loss."""
    if target.ndim == 2 and source_2d.shape[1] == target.shape[1]:
        return source_2d
    mid = np.mean(source_2d, axis=1, dtype=np.float32)
    rms_power = np.sqrt(np.mean(np.square(source_2d), axis=1, dtype=np.float32))
    mid_rms = float(np.sqrt(np.mean(np.square(mid), dtype=np.float64)))
    pwr_rms = float(np.sqrt(np.mean(np.square(rms_power), dtype=np.float64)))
    mono = (
        source_2d[:, int(np.argmax(np.mean(np.square(source_2d), axis=0)))]
        if pwr_rms > 1e-6 and mid_rms < 0.35 * pwr_rms
        else mid
    ).astype(np.float32, copy=False)
    if target.ndim == 1:
        return mono
    if target.shape[1] == 1:
        return mono[:, None]
    return np.repeat(mono[:, None], target.shape[1], axis=1)


def apply_vocal_arrangement(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    sample_rate: int,
    *,
    stems: dict[str, str] | None,
    loop_report: dict[str, Any],
    open_midi: list[int],
    mode: str,
    work_dir: Path,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """Arrange singing only from available, sample-aligned separated vocal evidence."""
    report: dict[str, Any] = {
        "mode": mode,
        "status": "instrument_preserved",
        "inserted": 0,
    }
    if mode == "instrument" or (
        mode == "adaptive" and not loop_report.get("loop_detected")
    ):
        return notes, audio, report
    stems = stems or {}
    vocal_path = Path(stems.get("vocals", "missing_vocals"))
    references = [
        Path(stems[name])
        for name in ("guitar", "piano", "other")
        if name in stems and Path(stems[name]).is_file()
    ]
    if not vocal_path.is_file() or not references:
        report["reason"] = "separated_vocal_or_instrumental_audio_unavailable"
        return notes, audio, report
    vocal, sr = sf.read(vocal_path, dtype="float32", always_2d=True)
    n_frames = int(audio.shape[0])
    if sr != sample_rate or int(vocal.shape[0]) != n_frames:
        raise ValueError("Vocal source is not sample-aligned with arrangement audio")
    reference: np.ndarray | None = None
    divisor = gcd(4000, sample_rate)
    for path in references:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        if sr != sample_rate or int(data.shape[0]) != n_frames:
            raise ValueError("Instrumental source is not sample-aligned")
        reduced = resample_poly(
            _match_channels(data, vocal),
            4000 // divisor,
            sample_rate // divisor,
            axis=0,
        )
        reference = reduced if reference is None else reference + reduced
    assert reference is not None
    frames = extract_vocal_frames(vocal_path, work_dir)
    arranged, report = arrange_vocal_phrases(
        notes,
        vocal_notes_from_frames(frames),
        instrumental_audio=reference,
        sample_rate=4000,
        loop_report=loop_report,
        open_midi=open_midi,
        mode=mode,
        vocal_frames=frames,
    )
    report["vocal_source"] = str(vocal_path)
    report["instrumental_sources"] = [str(p) for p in references]
    raw_intervals = report.get("intervals")
    intervals = list(raw_intervals) if isinstance(raw_intervals, list) else []
    result = blend_arrangement_audio(
        audio,
        _match_channels(vocal, audio),
        sample_rate,
        intervals,
    )
    return arranged, result, report
