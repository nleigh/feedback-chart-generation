"""Fit a shared reference clock and verify it on disjoint audio excerpts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks, resample_poly, stft

Window = tuple[float, float]
_HOP_SECONDS = 0.05


def guitar_chroma(path: Path) -> tuple[np.ndarray, float]:
    """Measure pitch-class evidence with stereo power and a 50 ms hop."""
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        duration = len(stream) / rate
        if not 1 <= duration <= 600 or not 1 <= stream.channels <= 2:
            raise ValueError(
                "Use mono or stereo audio between one second and ten minutes"
            )
        audio = stream.read(dtype="float32", always_2d=True)
    divisor = math.gcd(rate, 16000)
    audio = resample_poly(audio, 16000 // divisor, rate // divisor, axis=0)
    freq, _, spec = stft(audio, 16000, nperseg=4096, noverlap=3296, nfft=8192, axis=0)
    power = np.mean(np.abs(spec) ** 2, axis=1)
    chroma = np.zeros((power.shape[1], 12), dtype=np.float64)
    band = np.flatnonzero((freq >= 65) & (freq < 790))
    pitches = 69 + 12 * np.log2(freq[band] / 440)
    rounded = np.rint(pitches)
    classes = np.full(len(freq), -1)
    classes[band] = np.where(
        np.abs(pitches - rounded) < 0.35, rounded.astype(int) % 12, -1
    )
    for i, frame in enumerate(power.T):
        peaks = find_peaks(frame, height=max(float(frame.max()) * 0.022, 1e-12))[0]
        peaks = peaks[classes[peaks] >= 0]
        np.add.at(chroma[i], classes[peaks], np.sqrt(frame[peaks]))
    return chroma, duration


def fit_reference_clock(
    chroma: np.ndarray,
    duration: float,
    events: list[dict],
    *,
    fit_window: Window,
    verification_windows: list[Window],
) -> dict:
    """Estimate scale and offset, then reject windows without distinct support."""
    if (
        chroma.ndim != 2
        or chroma.shape[1] != 12
        or len(chroma) < 2
        or not np.isfinite(chroma).all()
        or not math.isfinite(duration)
        or duration <= 0
    ):
        raise ValueError("Expected finite twelve-class recording evidence")
    windows = sorted([fit_window, *verification_windows])
    if (
        not verification_windows
        or any(
            not math.isfinite(lo) or not math.isfinite(hi) or not 0 <= lo < hi
            for lo, hi in windows
        )
        or any(left[1] > right[0] for left, right in zip(windows, windows[1:]))
    ):
        raise ValueError("Choose finite, disjoint fit and verification windows")
    raw_times = np.array([n["t"] for n in events], dtype=float)
    raw_pitches = np.array([n["midi"] for n in events], dtype=int) % 12
    if not np.isfinite(raw_times).all():
        raise ValueError("Reference onset times must be finite")
    chroma = (chroma - chroma.mean(axis=0)) / np.maximum(chroma.std(axis=0), 1e-8)

    def window_events(window: Window) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = window
        keep = (raw_times >= lo) & (raw_times < hi)
        return raw_times[keep], raw_pitches[keep]

    def evaluate(
        note_times: np.ndarray, pitches: np.ndarray, scale: float, offset: np.ndarray
    ) -> np.ndarray:
        points = (note_times * scale + offset[:, None] + 0.04) / _HOP_SECONDS
        valid = (points >= 0) & (points < min(len(chroma) - 1, duration / _HOP_SECONDS))
        grid = np.clip(points, 0, len(chroma) - 2)
        indices = np.floor(grid).astype(int)
        fraction = grid - indices
        samples = (1 - fraction) * chroma[indices, pitches] + fraction * chroma[
            indices + 1, pitches
        ]
        return np.where(valid.all(axis=1), samples.mean(axis=1), -np.inf)

    times, pitches = window_events(fit_window)
    if len(times) < 24 or len(set(pitches)) < 4:
        raise ValueError("Fit window needs at least 24 attacks and four pitch classes")
    offsets = np.linspace(-16, 16, 161)
    scales = np.linspace(0.97, 1.03, 31)
    fitted = np.stack([evaluate(times, pitches, scale, offsets) for scale in scales])
    i, j = np.unravel_index(fitted.argmax(), fitted.shape)
    if not np.isfinite(fitted[i, j]):
        raise ValueError("Fit window is outside the searchable recording timeline")
    scale, offset = float(scales[i]), float(offsets[j])
    score = float(fitted[i, j])
    midpoint = float(np.mean(times))
    separation = abs((scales[:, None] - scale) * midpoint + offsets[None, :] - offset)
    rivals = fitted[(separation >= 0.35) & np.isfinite(fitted)]
    rival = float(rivals.max()) if rivals.size else None
    distinctive = score >= 0.45 and (rival is None or score - rival >= 0.20)

    checks: list[dict[str, object]] = []
    slices: list[tuple[float, float]] = []
    for lo, hi in verification_windows:
        boundaries = np.linspace(lo, hi, math.ceil((hi - lo) / 30) + 1)
        slices.extend((float(a), float(b)) for a, b in zip(boundaries, boundaries[1:]))
    for window in slices:
        times, pitches = window_events(window)
        row = dict(window=list(window), attacks=len(times), accepted=False)
        checks.append(row)
        if len(times) < 24 or len(set(pitches)) < 4:
            row["reason"] = "insufficient_pitch_evidence"
            continue
        center = evaluate(times, pitches, scale, np.array([offset]))[0]
        if not np.isfinite(center):
            row["reason"] = "outside_recording"
            continue
        pitch_controls = [
            evaluate(times, (pitches + shift) % 12, scale, np.array([offset]))[0]
            for shift in (-1, 1)
        ]
        time_controls = evaluate(times, pitches, scale, offset + np.array([-2.0, 2.0]))
        controls = [
            float(x) for x in [*pitch_controls, *time_controls] if np.isfinite(x)
        ]
        local_offsets = np.linspace(-0.4, 0.4, 17)
        local = evaluate(times, pitches, scale, offset + local_offsets)
        local_shift = float(local_offsets[local.argmax()])
        accepted = bool(
            distinctive
            and center >= 0.45
            and center - max(controls) >= 0.30
            and abs(local_shift) <= 0.15001
        )
        row.update(
            accepted=accepted,
            score=float(center),
            best_control=max(controls),
            best_local_shift=local_shift,
            reason="accepted" if accepted else "weak_or_shifted_pitch_evidence",
        )
    return dict(
        scale=scale,
        offset_sec=offset,
        fit_window=list(fit_window),
        fit_score=score,
        rival_fit_score=rival,
        distinctive_fit=distinctive,
        verification=checks,
    )
