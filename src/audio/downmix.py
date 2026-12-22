"""Phase-safe mono audio for transcription, review and calibrated DSP features."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np


def as_channels_first(audio: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D audio array to ``(channels, samples)`` float32."""
    arr = audio.astype(np.float32, copy=False)
    if arr.ndim == 1:
        return arr[np.newaxis, :]
    if arr.shape[0] <= 2 and arr.shape[0] < arr.shape[-1]:
        return arr
    return arr.T


def energy_guarded_mono(audio: np.ndarray) -> np.ndarray:
    """Downmix 1D/2D audio to 1D float32 mono without cancelling ``L ≈ -R`` stems."""
    ch = as_channels_first(audio)
    if ch.shape[0] == 1 or ch.shape[1] == 0:
        return ch[0].astype(np.float32, copy=False)
    mid = np.mean(ch, axis=0, dtype=np.float32)
    mid_e = float(np.mean(np.square(mid, dtype=np.float64)))
    pwr_e = float(np.mean(np.square(ch, dtype=np.float64)))
    if pwr_e > 1e-12 and mid_e < 0.15 * pwr_e:
        diff = (ch[0] - ch[1]) * np.float32(0.5)
        diff_e = float(np.mean(np.square(diff, dtype=np.float64)))
        if diff_e >= mid_e:
            return diff.astype(np.float32, copy=False)
        dom = int(np.argmax(np.mean(np.square(ch, dtype=np.float64), axis=1)))
        return ch[dom].astype(np.float32, copy=False)
    return mid


def phase_safe_stereo_to_mono(
    audio: np.ndarray,
    sample_rate: int = 44100,
    *,
    dominant_phase: bool = False,
) -> tuple[np.ndarray, dict[str, object]]:
    """Collapse stereo audio to mono without destructive out-of-phase guitar cancellation.

    When double-tracked guitars are panned or out of phase (Pearson r < 0.25), naive
    (L + R) / 2 downmixing destroys fundamentals and transients before TART sees them.
    Anti-phase pairs (r < -0.25) invert R cleanly; uncorrelated wide-panned pairs use
    STFT stereo-power magnitude. For review audio, use the louder channel's
    phase in each bin so unrelated partials retain their original phase.
    Transcription keeps the existing cross-channel alignment by default.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr, {"mode": "already_mono", "stereo_corr": 1.0}
    if arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    if arr.shape[1] == 1:
        return arr[:, 0], {"mode": "already_mono", "stereo_corr": 1.0}

    left = arr[:, 0].astype(np.float32, copy=False)
    right = arr[:, 1].astype(np.float32, copy=False)
    norm_l = float(np.linalg.norm(left))
    norm_r = float(np.linalg.norm(right))
    if norm_l < 1e-8 and norm_r < 1e-8:
        return np.zeros(len(left), dtype=np.float32), {
            "mode": "silent",
            "stereo_corr": 1.0,
        }
    if norm_r < 1e-8:
        return left.copy(), {"mode": "left_only", "stereo_corr": 1.0}
    if norm_l < 1e-8:
        return right.copy(), {"mode": "right_only", "stereo_corr": 1.0}

    corr = float(np.dot(left, right) / (norm_l * norm_r + 1e-12))
    lr_db = 20.0 * math.log10((norm_l + 1e-12) / (norm_r + 1e-12))

    if corr < -0.25:
        mono = (0.5 * (left - right)).astype(np.float32)
        mode = "polarity_inverted_sum"
    elif corr < 0.25:
        import librosa

        n_fft = 2048 if sample_rate >= 32000 else 1024
        hop = n_fft // 4
        sl = librosa.stft(left, n_fft=n_fft, hop_length=hop)
        sr_stft = librosa.stft(right, n_fft=n_fft, hop_length=hop)
        mag_l = np.abs(sl)
        mag_r = np.abs(sr_stft)
        power_mag = np.sqrt(0.5 * (mag_l * mag_l + mag_r * mag_r))
        phase = np.angle(np.where(mag_l >= mag_r, sl, sr_stft))
        if not dominant_phase:
            cross_f = np.sum(sl * np.conj(sr_stft), axis=1, keepdims=True)
            rot = np.where(
                np.abs(cross_f) > 1e-12,
                cross_f / (np.abs(cross_f) + 1e-12),
                1.0 + 0.0j,
            )
            aligned_sum = sl + rot * sr_stft
            phase = np.where(np.abs(aligned_sum) > 1e-8, np.angle(aligned_sum), phase)
        mono = librosa.istft(
            power_mag * np.exp(1j * phase),
            hop_length=hop,
            length=len(left),
        ).astype(np.float32)
        mode = "stft_stereo_power"
    else:
        mono = (0.5 * (left + right)).astype(np.float32)
        mode = "coherent_sum"

    return mono, {
        "mode": mode,
        "stereo_corr": round(corr, 4),
        "lr_balance_db": round(lr_db, 2),
    }


def phase_safe_mono_array(
    audio: np.ndarray,
    sample_rate: int = 44100,
    *,
    policy: Literal["stereo_power", "energy"] = "stereo_power",
) -> np.ndarray:
    """Return mono samples without the report.

    Use stereo power for transcription. Existing feature extractors calibrated
    on the time-domain energy guard select that policy explicitly.
    """
    if policy == "energy":
        return energy_guarded_mono(audio)
    if policy != "stereo_power":
        raise ValueError(f"Unknown downmix policy: {policy!r}")
    return phase_safe_stereo_to_mono(audio, sample_rate)[0]
