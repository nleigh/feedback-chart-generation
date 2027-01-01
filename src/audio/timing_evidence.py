"""Phase-safe attack evidence on the decoded playback clock."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import resample_poly
import soundfile as sf

from src.packaging.validation import MAX_DURATION

_RATE = 12000
_HOP = 60
_SEARCH_MS = 600


@dataclass
class AttackEvidence:
    """Broadband flux at 5 ms and pitched rises at 10 ms on a common origin."""

    flux: np.ndarray
    rises: np.ndarray
    columns: dict[int, int]


def _spectrum(samples: np.ndarray, size: int, hop: int) -> np.ndarray:
    window = np.hanning(size).astype("f")
    frames = sliding_window_view(samples, size, axis=0)[::hop]
    spectrum = rfft(frames * window, axis=-1)
    return np.sqrt((np.abs(spectrum) ** 2).mean(axis=1))


def _features(samples: np.ndarray, bins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    broadband = np.log1p(6 * _spectrum(samples[120:-120], 240, _HOP)[:, 1:])
    flux = np.maximum(0, broadband[2:] - broadband[:-2]).mean(axis=1)
    magnitude = _spectrum(samples, 480, 2 * _HOP)
    peaks = magnitude[:, bins]
    sides = (magnitude[:, bins - 2] + magnitude[:, bins + 2]) * 0.5
    tonal = np.maximum(0, peaks - sides)
    rises = np.maximum(0, np.diff(tonal, axis=0)).max(axis=2)
    return flux, rises


def decode_attacks(
    audio: sf.SoundFile, duration: float, pitches: list[int]
) -> AttackEvidence:
    """Stream features without downmix cancellation or resetting time at blocks."""
    rate = audio.samplerate
    if (
        not 8000 <= rate <= 192000
        or not 1 <= audio.channels <= 8
        or not 0 < audio.frames / rate <= MAX_DURATION
        or abs(audio.frames / rate - duration) > 0.1
    ):
        raise ValueError("Playback audio length or format disagrees with the package")
    hz = 440 * 2 ** ((np.asarray(pitches) - 69) / 12)
    bins = np.rint(hz[:, None] * [1, 2, 3] / 25).astype(int).clip(2, 238)
    size = math.ceil(audio.frames * 200 / rate)
    flux = np.zeros(size, dtype="f")
    rises = np.zeros(((size + 1) // 2, len(pitches)), dtype="f")
    tail = np.zeros((300, audio.channels), dtype="f")
    decoded = 0
    start = 0
    for block in audio.blocks(blocksize=5 * rate, dtype="float32", always_2d=True):
        decoded += len(block)
        if decoded > audio.frames or not np.isfinite(block).all():
            raise ValueError("Invalid playback samples")
        chunk = resample_poly(block, _RATE, rate, axis=0)
        samples = np.concatenate((tail, chunk))
        if decoded == audio.frames:
            samples = np.pad(samples, ((0, 360), (0, 0)))
        tail = samples[-540:].copy()
        if len(samples) < 600:
            continue
        wide, pitched = _features(samples, bins)
        count = min(len(wide), size - start)
        flux[start : start + count] = wide[:count]
        rises[start // 2 : (start + count + 1) // 2] = pitched[: (count + 1) // 2]
        start += count
    if decoded != audio.frames or start != size:
        raise ValueError("Truncated playback audio")
    flux /= 0.002 + uniform_filter1d(flux, 201)
    return AttackEvidence(
        np.minimum(flux, 10), rises, {m: i for i, m in enumerate(pitches)}
    )


def lag_profile(
    evidence: AttackEvidence, times: np.ndarray, midi: np.ndarray, *, pitched: bool
) -> dict[str, Any]:
    """Compare all lags with the same attacks. Positive means notes come early."""
    step = 10 if pitched else 5
    radius = _SEARCH_MS // step
    offsets = np.arange(-radius, radius + 1)
    grid = evidence.rises if pitched else evidence.flux
    centers = np.rint(times * (1000 // step)).astype(int)
    keep = (centers >= radius) & (centers + radius < len(grid))
    indices = centers[keep, None] + offsets
    if not len(indices):
        return {"attacks": 0, "lag_ms": None, "reason": "sparse"}
    if pitched:
        columns = np.array([evidence.columns[key] for key in midi[keep]])
        rows = grid[indices, columns[:, None]]
        rows /= 0.1 + rows.mean(axis=1, keepdims=True)
        rows = np.minimum(10, rows)
    else:
        rows = grid[indices]
    score = gaussian_filter1d(rows.mean(axis=0), 9 / step)
    best = int(score.argmax())
    baseline = np.median(score)
    height = score[best] - baseline
    other = np.abs(offsets - offsets[best]) * step >= 80
    second = int(np.argmax(np.where(other, score, -1)))
    near = np.abs(offsets - offsets[best]) * step <= 20
    result = {
        "attacks": len(rows),
        "peak_ms": int(offsets[best] * step),
        "second_ms": int(offsets[second] * step),
        "contrast": round(float(height), 3),
        "z": round(
            float(height / (0.01 + 1.4826 * np.median(np.abs(score - baseline)))), 2
        ),
        "margin": round(float((score[best] - score[second]) / max(height, 0.001)), 3),
        "support": round(float(np.mean(rows[:, near].max(axis=1) > 1.5)), 3),
    }
    reason = None
    if len(rows) < 10:
        reason = "sparse"
    elif (
        result["contrast"] < (0.18 if pitched else 0.12)
        or result["support"] < 0.28
        or result["z"] < 4
    ):
        reason = "weak"
    elif abs(result["peak_ms"]) >= _SEARCH_MS - 20:
        reason = "search_boundary"
    elif result["margin"] < 0.15:
        reason = "ambiguous_peak"
    return {
        **result,
        "lag_ms": result["peak_ms"] if reason is None else None,
        "reason": reason,
    }
