"""ITU-R BS.1770-4 integrated LUFS loudness and RMS chorus preview selection."""

from __future__ import annotations

import importlib
import math

import numpy as np
from scipy.signal import bilinear, sosfilt, tf2sos


def _k_weighting_sos(sample_rate: int) -> np.ndarray:
    """Build 2-stage ITU-R BS.1770-4 K-weighting SOS filter for ``sample_rate``."""
    fs = float(sample_rate)
    # Stage 1: pre-filter high-shelf (+4 dB above ~1.68 kHz)
    db_gain = 3.999843853973347
    f0 = 1681.974450955533
    q_s1 = 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    v_h = 10.0 ** (db_gain / 20.0)
    v_b = v_h**0.4996667741545416
    a0 = 1.0 + k / q_s1 + k * k
    b1 = np.array(
        [
            (v_h + v_b * k / q_s1 + k * k) / a0,
            2.0 * (k * k - v_h) / a0,
            (v_h - v_b * k / q_s1 + k * k) / a0,
        ],
        dtype=np.float64,
    )
    a1 = np.array(
        [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q_s1 + k * k) / a0],
        dtype=np.float64,
    )

    # Stage 2: RLB 2nd-order high-pass filter (~38.135 Hz)
    f_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    w0 = 2.0 * math.pi * f_hp
    b2, a2 = bilinear([1.0, 0.0, 0.0], [1.0, w0 / q_hp, w0 * w0], fs=fs)
    sos1 = tf2sos(b1, a1)
    sos2 = tf2sos(b2, a2)
    return np.vstack([sos1, sos2])


def compute_integrated_lufs(audio: np.ndarray, sample_rate: int) -> float:
    """Compute ITU-R BS.1770-4 integrated loudness in LUFS (uses pyloudnorm if installed)."""
    if audio.size == 0 or sample_rate <= 0:
        return float("-inf")

    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] <= 6 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]

    try:
        pyloudnorm = importlib.import_module("pyloudnorm")

        meter = pyloudnorm.Meter(int(sample_rate))
        val = float(meter.integrated_loudness(arr))
        if math.isfinite(val):
            return val
    except Exception:
        pass

    sos = _k_weighting_sos(sample_rate)
    filtered = sosfilt(sos, arr, axis=0)
    block_len = max(1, int(round(0.400 * sample_rate)))
    step = max(1, int(round(0.100 * sample_rate)))
    n_samples = filtered.shape[0]
    if n_samples < block_len:
        mean_sq = float(np.sum(np.mean(filtered**2, axis=0)))
        if mean_sq <= 1e-18:
            return float("-inf")
        return float(-0.691 + 10.0 * math.log10(mean_sq))

    block_energies: list[float] = []
    for start in range(0, n_samples - block_len + 1, step):
        seg = filtered[start : start + block_len]
        z_sum = float(np.sum(np.mean(seg**2, axis=0)))
        block_energies.append(z_sum)

    if not block_energies:
        return float("-inf")

    z_arr = np.asarray(block_energies, dtype=np.float64)
    l_blocks = np.where(
        z_arr > 1e-18, -0.691 + 10.0 * np.log10(np.maximum(z_arr, 1e-18)), -120.0
    )
    above_abs = z_arr[l_blocks > -70.0]
    if above_abs.size == 0:
        return float("-inf")

    gamma_r = -0.691 + 10.0 * math.log10(float(np.mean(above_abs))) - 10.0
    above_rel = z_arr[(l_blocks > -70.0) & (l_blocks > gamma_r)]
    if above_rel.size == 0:
        return float("-inf")
    return float(-0.691 + 10.0 * math.log10(float(np.mean(above_rel))))


def normalize_audio_loudness(
    audio: np.ndarray,
    sample_rate: int,
    *,
    target_lufs: float = -14.0,
    true_peak_db: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Normalize audio to ``target_lufs`` with soft true-peak limiting."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or sample_rate <= 0:
        return arr.copy(), 0.0
    lufs = compute_integrated_lufs(arr, sample_rate)
    if not math.isfinite(lufs):
        return arr.copy(), 0.0
    gain_db = float(target_lufs) - float(lufs)
    peak = float(np.max(np.abs(arr)))
    ceiling = float(10.0 ** (float(true_peak_db) / 20.0))
    if peak > 1e-9:
        max_linear_gain_db = 20.0 * math.log10(ceiling / peak)
        applied_db = min(gain_db, max_linear_gain_db)
    else:
        applied_db = 0.0
    scaled = arr * float(10.0 ** (applied_db / 20.0))
    scaled = np.clip(scaled, -ceiling, ceiling).astype(np.float32)
    return scaled, round(applied_db, 2)


def target_audio_volume_db(
    audio: np.ndarray,
    sample_rate: int,
    *,
    min_db: float = -12.0,
    max_db: float = 6.0,
) -> float:
    """Return clamped target audio volume offset in dB."""
    lufs = compute_integrated_lufs(audio, sample_rate)
    if not math.isfinite(lufs):
        return 0.0
    raw = -16.0 - lufs
    return round(min(float(max_db), max(float(min_db), raw)), 1)


def select_preview_window(
    audio: np.ndarray,
    sample_rate: int,
    *,
    clip_len: float = 25.0,
    min_start_sec: float = 10.0,
    tail_margin_sec: float = 2.0,
) -> float:
    """Pick the start time of the highest-energy ``clip_len``-second preview window."""
    if audio.size == 0 or sample_rate <= 0:
        return 0.0
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        mono = np.mean(
            arr, axis=0 if arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0] else 1
        )
    else:
        mono = arr
    duration = float(len(mono)) / float(sample_rate)
    if duration <= clip_len + 1.0:
        return 0.0

    hop = max(1, int(round(0.1 * sample_rate)))
    n_frames = len(mono) // hop
    if n_frames < 4:
        return round(min(max(0.0, duration * 0.25), max(0.0, duration - clip_len)), 2)

    trimmed = mono[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-12)
    win_frames = max(1, int(round(clip_len / (hop / float(sample_rate)))))
    if win_frames >= len(rms):
        return 0.0

    energy = np.convolve(rms, np.ones(win_frames, dtype=np.float64), mode="valid")
    times = np.arange(len(energy), dtype=np.float64) * (hop / float(sample_rate))
    max_start = max(0.0, duration - clip_len - tail_margin_sec)
    lo_start = min(min_start_sec, max_start)
    valid = (times >= lo_start) & (times <= max_start)
    if np.any(valid):
        valid_idxs = np.flatnonzero(valid)
        best_idx = int(valid_idxs[int(np.argmax(energy[valid_idxs]))])
        return round(float(times[best_idx]), 2)
    return round(float(times[int(np.argmax(energy))]), 2)
