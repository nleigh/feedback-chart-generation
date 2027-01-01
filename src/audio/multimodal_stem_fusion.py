"""Dual-channel master/stem audio fusion and multi-resolution CQT spectrogram generation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch


@dataclass(frozen=True)
class StemRoutingAudit:
    """Audit report for Demucs guitar-to-vocals/other misrouting detection."""

    fusion_applied: bool
    guitar_dropout_ratio: float
    guitar_rms_db: float
    companion_rms_db: float
    reason: str


@dataclass
class DualStemFeatures:
    """Fused features containing master audio, stem audio, and multi-resolution CQT representations."""

    fused_audio: torch.Tensor  # Shape: (2, samples) -> [0: master, 1: guitar_stem]
    cqt_spectrogram: torch.Tensor  # Shape: (channels, bins, frames)
    sample_rate: int = 22050
    low_band_cqt: torch.Tensor | None = None
    high_band_cqt: torch.Tensor | None = None


def compute_multiresolution_cqt(
    audio_np: np.ndarray,
    sample_rate: int = 22050,
    hop_length: int = 512,
    n_bins: int = 168,
    bins_per_octave: int = 24,
    split_frequency: float = 250.0,
    high_hop_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute multi-resolution CQT splitting low fundamental and high transient bands.

    Parameters
    ----------
    audio_np : np.ndarray
        1D floating-point mono audio array.
    sample_rate : int
        Audio sampling rate in Hz (default: 22050).
    hop_length : int
        Hop length in samples (default: 512).
    n_bins : int
        Total number of CQT frequency bins (default: 168).
    bins_per_octave : int
        Number of bins per octave (default: 24).
    split_frequency : float
        Frequency separating the fundamental and transient bands.
    high_hop_length : int | None
        Hop length for the transient band. Defaults to half ``hop_length``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        (fused_cqt, low_band_cqt, high_band_cqt) tensors.
    """
    fmin = librosa.note_to_hz("E2")  # ~82.41 Hz
    if split_frequency <= fmin:
        raise ValueError("split_frequency must be greater than E2")
    if high_hop_length is None:
        high_hop_length = max(1, hop_length // 2)
    if high_hop_length <= 0:
        raise ValueError("high_hop_length must be greater than zero")

    full_cqt = np.abs(
        librosa.cqt(
            audio_np,
            sr=sample_rate,
            hop_length=hop_length,
            n_bins=n_bins,
            bins_per_octave=bins_per_octave,
            fmin=fmin,
        )
    )

    n_bins_low = min(
        n_bins,
        max(1, math.ceil(bins_per_octave * math.log2(split_frequency / fmin))),
    )
    low_cqt = full_cqt[:n_bins_low, :]

    n_bins_high = n_bins - n_bins_low
    if n_bins_high > 0:
        high_fmin = fmin * (2 ** (n_bins_low / bins_per_octave))
        high_cqt = np.abs(
            librosa.cqt(
                audio_np,
                sr=sample_rate,
                hop_length=high_hop_length,
                n_bins=n_bins_high,
                bins_per_octave=bins_per_octave,
                fmin=high_fmin,
            )
        )
    else:
        high_cqt = np.empty((0, full_cqt.shape[1]), dtype=full_cqt.dtype)

    full_db = librosa.amplitude_to_db(full_cqt, ref=np.max)
    low_db = (
        librosa.amplitude_to_db(low_cqt, ref=np.max) if low_cqt.size > 0 else low_cqt
    )
    high_db = (
        librosa.amplitude_to_db(high_cqt, ref=np.max) if high_cqt.size > 0 else high_cqt
    )

    return (
        torch.from_numpy(full_db).to(dtype=torch.float32),
        torch.from_numpy(low_db).to(dtype=torch.float32),
        torch.from_numpy(high_db).to(dtype=torch.float32),
    )


def fuse_audio_stems(
    master_audio: torch.Tensor,
    guitar_stem: torch.Tensor,
    sample_rate: int = 22050,
) -> DualStemFeatures:
    """Combine master mix and isolated guitar stem into normalized dual-channel representation."""
    # Ensure 1D mono per channel
    if master_audio.ndim > 1:
        master_audio = master_audio.mean(dim=0)
    if guitar_stem.ndim > 1:
        guitar_stem = guitar_stem.mean(dim=0)

    # Align lengths
    min_len = min(master_audio.shape[-1], guitar_stem.shape[-1])
    master_audio = master_audio[:min_len]
    guitar_stem = guitar_stem[:min_len]

    # Stack into (2, min_len) and normalize amplitude
    dual_audio = torch.stack([master_audio, guitar_stem], dim=0)
    max_val = float(torch.max(torch.abs(dual_audio)))
    if max_val > 0.0:
        dual_audio = dual_audio / max_val

    # Compute multi-resolution CQT spectrograms for both channels
    cqt_channels: list[torch.Tensor] = []
    low_channels: list[torch.Tensor] = []
    high_channels: list[torch.Tensor] = []

    for ch in range(2):
        ch_np = dual_audio[ch].detach().cpu().numpy()
        full_cqt, low_cqt, high_cqt = compute_multiresolution_cqt(
            ch_np, sample_rate=sample_rate
        )
        cqt_channels.append(full_cqt)
        low_channels.append(low_cqt)
        high_channels.append(high_cqt)

    cqt_tensor = torch.stack(cqt_channels, dim=0)
    low_tensor = torch.stack(low_channels, dim=0)
    high_tensor = torch.stack(high_channels, dim=0)

    return DualStemFeatures(
        fused_audio=dual_audio,
        cqt_spectrogram=cqt_tensor,
        sample_rate=sample_rate,
        low_band_cqt=low_tensor,
        high_band_cqt=high_tensor,
    )


def _to_mono_np(audio: np.ndarray) -> np.ndarray:
    from src.ml.guitar_acoustics import phase_safe_stereo_to_mono

    return phase_safe_stereo_to_mono(audio)


def _rms_db(signal: np.ndarray) -> float:
    if signal.size == 0:
        return -100.0
    rms = float(np.sqrt(np.mean(np.square(signal, dtype=np.float64)) + 1e-12))
    return 20.0 * math.log10(rms + 1e-12)


def detect_guitar_stem_misrouting(
    stems: dict[str, np.ndarray],
    sample_rate: int = 22050,
    has_sung_lyrics: bool = False,
    dropout_margin_db: float = 8.0,
    min_dropout_ratio: float = 0.25,
) -> StemRoutingAudit:
    """Detect whether Demucs misrouted clean/neck-pickup guitar into vocals or other.

    Parameters
    ----------
    stems : dict[str, np.ndarray]
        Mapping of stem name (``guitar``, ``vocals``, ``other``, ``piano``) to waveform.
    sample_rate : int
        Sampling rate in Hz.
    has_sung_lyrics : bool
        Whether verified sung lyrics were detected in the vocals stem.
    dropout_margin_db : float
        Minimum dB excess of companion harmonic stems over ``guitar`` in a window
        to count that window as a guitar-stem dropout.
    min_dropout_ratio : float
        Fraction of active windows with guitar dropout required to trigger fusion.

    Returns
    -------
    StemRoutingAudit
        Diagnostic summary and decision flag.
    """
    if "guitar" not in stems:
        raise ValueError("stems mapping must contain a 'guitar' entry")

    guitar_mono = _to_mono_np(stems["guitar"])
    companion_parts: list[np.ndarray] = []
    for name in ("vocals", "other", "piano"):
        if name in stems and stems[name].size > 0:
            if has_sung_lyrics and name == "vocals":
                continue
            companion_parts.append(_to_mono_np(stems[name]))

    if not companion_parts:
        g_db = _rms_db(guitar_mono)
        return StemRoutingAudit(
            fusion_applied=False,
            guitar_dropout_ratio=0.0,
            guitar_rms_db=round(g_db, 2),
            companion_rms_db=-100.0,
            reason="no_companion_harmonic_stems",
        )

    min_len = min([len(guitar_mono), *(len(p) for p in companion_parts)])
    if min_len == 0:
        return StemRoutingAudit(
            fusion_applied=False,
            guitar_dropout_ratio=0.0,
            guitar_rms_db=-100.0,
            companion_rms_db=-100.0,
            reason="empty_stem_audio",
        )

    guitar_mono = guitar_mono[:min_len]
    companion_sum = np.zeros(min_len, dtype=np.float32)
    for part in companion_parts:
        companion_sum += part[:min_len]

    win_len = max(256, int(sample_rate))
    active_windows = 0
    dropout_windows = 0
    for start in range(0, min_len, win_len):
        g_win = guitar_mono[start : start + win_len]
        c_win = companion_sum[start : start + win_len]
        g_w_db = _rms_db(g_win)
        c_w_db = _rms_db(c_win)
        if max(g_w_db, c_w_db) < -48.0:
            continue
        active_windows += 1
        if (c_w_db - g_w_db) >= dropout_margin_db or (
            g_w_db < -40.0 and c_w_db >= -34.0
        ):
            dropout_windows += 1

    dropout_ratio = (
        float(dropout_windows) / float(active_windows) if active_windows > 0 else 0.0
    )
    g_total_db = _rms_db(guitar_mono)
    c_total_db = _rms_db(companion_sum)
    should_fuse = dropout_ratio >= min_dropout_ratio or (
        not has_sung_lyrics and (c_total_db - g_total_db) >= 4.5
    )
    reason = (
        "misrouted_clean_guitar_recovered" if should_fuse else "guitar_stem_healthy"
    )
    return StemRoutingAudit(
        fusion_applied=should_fuse,
        guitar_dropout_ratio=round(dropout_ratio, 4),
        guitar_rms_db=round(g_total_db, 2),
        companion_rms_db=round(c_total_db, 2),
        reason=reason,
    )


def fuse_misrouted_guitar_stems(
    stems: dict[str, np.ndarray],
    sample_rate: int = 22050,
    has_sung_lyrics: bool = False,
) -> tuple[np.ndarray, StemRoutingAudit]:
    """Recover misrouted clean guitar energy from companion non-percussion stems.

    When Demucs routes warm neck-pickup or solo clean guitar into ``vocals`` or
    ``other``, this gate fuses the non-percussion harmonic stems (or patches
    dropout windows when sung vocals are present) and applies peak-safe limiting.
    """
    audit = detect_guitar_stem_misrouting(
        stems, sample_rate=sample_rate, has_sung_lyrics=has_sung_lyrics
    )
    guitar = stems["guitar"]
    if not audit.fusion_applied:
        return guitar, audit

    include_names = ["guitar", "other", "piano"]
    if not has_sung_lyrics:
        include_names.append("vocals")

    present = [
        stems[name] for name in include_names if name in stems and stems[name].size > 0
    ]
    min_len = min(arr.shape[0] for arr in present)
    base_guitar = guitar[:min_len].astype(np.float32, copy=True)
    comp_only = [
        stems[name][:min_len].astype(np.float32, copy=False)
        for name in include_names
        if name != "guitar" and name in stems and stems[name].size > 0
    ]
    comp_sum = np.zeros_like(base_guitar, dtype=np.float32)
    for piece in comp_only:
        if piece.ndim < comp_sum.ndim:
            piece = np.expand_dims(piece, axis=-1)
        elif piece.ndim > comp_sum.ndim:
            piece = np.mean(piece, axis=-1)
        comp_sum += piece

    if has_sung_lyrics and audit.guitar_dropout_ratio < 0.70 and min_len > sample_rate:
        win_len = max(256, int(sample_rate))
        fade_len = min(win_len // 4, max(64, int(sample_rate * 0.04)))
        mask = np.zeros(min_len, dtype=np.float32)
        g_mono = _to_mono_np(base_guitar)
        c_mono = _to_mono_np(comp_sum)
        for start in range(0, min_len, win_len):
            end = min(min_len, start + win_len)
            g_w_db = _rms_db(g_mono[start:end])
            c_w_db = _rms_db(c_mono[start:end])
            if (c_w_db - g_w_db) >= 6.0 or (g_w_db < -40.0 and c_w_db >= -34.0):
                mask[start:end] = 1.0
        if fade_len > 1:
            kernel = np.hanning(fade_len * 2).astype(np.float32)
            kernel /= float(np.sum(kernel) + 1e-8)
            mask = np.convolve(mask, kernel, mode="same").astype(np.float32)
        if base_guitar.ndim == 2:
            fused = base_guitar + comp_sum * mask[:, np.newaxis]
        else:
            fused = base_guitar + comp_sum * mask
    else:
        fused = base_guitar + comp_sum

    peak = float(np.max(np.abs(fused))) if fused.size > 0 else 0.0
    if peak > 0.98:
        fused = fused * (0.98 / peak)
    return fused, audit


def fuse_misrouted_guitar_stem_files(
    stem_paths: dict[str, str],
    output_path: str,
    has_sung_lyrics: bool = False,
) -> tuple[str, StemRoutingAudit]:
    """Check WAV stem files for guitar misrouting and write a fused guitar WAV if needed."""
    if "guitar" not in stem_paths or not Path(stem_paths["guitar"]).is_file():
        raise FileNotFoundError("A valid guitar stem file is required")

    loaded: dict[str, np.ndarray] = {}
    sample_rate = 44100
    for name in ("guitar", "vocals", "other", "piano"):
        path_str = stem_paths.get(name)
        if path_str and Path(path_str).is_file():
            data, sr = sf.read(path_str, dtype="float32")
            loaded[name] = data
            if name == "guitar":
                sample_rate = int(sr)

    fused_audio, audit = fuse_misrouted_guitar_stems(
        loaded, sample_rate=sample_rate, has_sung_lyrics=has_sung_lyrics
    )
    if not audit.fusion_applied:
        return stem_paths["guitar"], audit

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), fused_audio, sample_rate, subtype="PCM_16")
    return str(out.resolve()), audit


def separate_repeating_background_audio(
    audio: np.ndarray,
    sample_rate: int = 22050,
    n_fft: int = 2048,
    hop_length: int = 512,
    min_loop_lag_sec: float = 2.0,
    margin_power: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate a guitar waveform into non-repeating Lead foreground and repeating loop background.

    Implements audio-domain REPET-SIM (Rafii & Pardo) via non-local cosine-similarity
    median filtering (``librosa.decompose.nn_filter``) over the STFT magnitude
    spectrogram and reconstructs phase-coherent waveforms via soft Wiener masking.

    Parameters
    ----------
    audio : np.ndarray
        1D mono or 2D stereo floating-point waveform.
    sample_rate : int
        Audio sample rate in Hz.
    n_fft : int
        STFT FFT window size.
    hop_length : int
        STFT hop length in samples.
    min_loop_lag_sec : float
        Minimum temporal separation in seconds for non-local similarity neighbors.
    margin_power : float
        Exponent for soft Wiener mask sharpening.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(foreground_lead_audio, repeating_loop_audio)`` with the same shape as ``audio``.
    """
    mono = _to_mono_np(audio)
    n_samples = len(mono)
    if n_samples < n_fft * 2:
        return audio.copy(), np.zeros_like(audio)

    stft_complex = librosa.stft(mono, n_fft=n_fft, hop_length=hop_length)
    mag, phase = librosa.magphase(stft_complex)
    n_frames = mag.shape[1]
    width_frames = max(
        3, min(n_frames // 3, int(round(min_loop_lag_sec * sample_rate / hop_length)))
    )
    if n_frames <= width_frames * 2 + 2:
        return audio.copy(), np.zeros_like(audio)

    rec = librosa.segment.recurrence_matrix(
        mag,
        width=width_frames,
        mode="affinity",
        metric="cosine",
        sparse=True,
    )
    mag_filter = librosa.decompose.nn_filter(
        mag,
        aggregate=np.median,
        rec=rec,
    )
    mag_bg = np.minimum(mag, mag_filter)
    mag_fg = np.maximum(0.0, mag - mag_bg)

    p_bg = np.power(mag_bg, margin_power)
    p_fg = np.power(mag_fg, margin_power)
    denom = p_bg + p_fg + 1e-10
    mask_fg = p_fg / denom
    mask_bg = p_bg / denom

    if audio.ndim == 1:
        fg_mono = librosa.istft(
            mask_fg * mag * phase, hop_length=hop_length, length=n_samples
        ).astype(np.float32)
        bg_mono = librosa.istft(
            mask_bg * mag * phase, hop_length=hop_length, length=n_samples
        ).astype(np.float32)
        return fg_mono, bg_mono

    channels_last = audio.shape[-1] <= 2 and audio.shape[0] > audio.shape[-1]
    ch_first = audio.T if channels_last else audio
    fg_channels: list[np.ndarray] = []
    bg_channels: list[np.ndarray] = []
    for ch_idx in range(ch_first.shape[0]):
        ch_stft = librosa.stft(
            ch_first[ch_idx].astype(np.float32, copy=False),
            n_fft=n_fft,
            hop_length=hop_length,
        )
        fg_ch = librosa.istft(
            mask_fg * ch_stft, hop_length=hop_length, length=n_samples
        ).astype(np.float32)
        bg_ch = librosa.istft(
            mask_bg * ch_stft, hop_length=hop_length, length=n_samples
        ).astype(np.float32)
        fg_channels.append(fg_ch)
        bg_channels.append(bg_ch)

    fg_out = np.stack(fg_channels, axis=-1 if channels_last else 0)
    bg_out = np.stack(bg_channels, axis=-1 if channels_last else 0)
    return fg_out, bg_out


def _solve_lag_fir_filter(
    src_ch: np.ndarray,
    tgt_ch: np.ndarray,
    fir_half_taps: int,
    reg_eye: np.ndarray,
) -> np.ndarray:
    """Solve regularized acausal FIR normal equations without a dense design matrix."""
    src = np.asarray(src_ch, dtype=np.float64)
    tgt = np.asarray(tgt_ch, dtype=np.float64)
    actual_len = len(src)
    n_taps = 2 * fir_half_taps + 1
    max_lag = min(2 * fir_half_taps, max(0, actual_len - 1))
    ac = np.zeros(2 * fir_half_taps + 1, dtype=np.float64)
    for d in range(max_lag + 1):
        ac[d] = float(np.dot(src, src)) if d == 0 else float(np.dot(src[:-d], src[d:]))
    r_xx = np.zeros((n_taps, n_taps), dtype=np.float64)
    r_xy = np.zeros(n_taps, dtype=np.float64)
    for i in range(n_taps):
        lag_i = i - fir_half_taps
        if lag_i == 0:
            r_xy[i] = float(np.dot(src, tgt))
        elif lag_i > 0:
            if lag_i < actual_len:
                r_xy[i] = float(np.dot(src[:-lag_i], tgt[lag_i:]))
        else:
            shift = -lag_i
            if shift < actual_len:
                r_xy[i] = float(np.dot(src[shift:], tgt[:-shift]))
        for j in range(i, n_taps):
            lag_j = j - fir_half_taps
            d = j - i
            lo = -lag_j if lag_j < 0 else 0
            hi = min(actual_len - d, actual_len - lag_j)
            if d >= actual_len or lo >= hi:
                val = 0.0
            else:
                val = ac[d]
                if lo > 0:
                    val -= float(np.dot(src[:lo], src[d : d + lo]))
                if hi < actual_len - d:
                    val -= float(np.dot(src[hi : actual_len - d], src[hi + d :]))
            r_xx[i, j] = val
            r_xx[j, i] = val
    scale = max(1e-8, float(np.trace(r_xx)) / float(n_taps))
    h = np.linalg.solve(r_xx + scale * reg_eye, r_xy)
    return np.convolve(src, h, mode="same").astype(np.float32)


def _apply_loop_fir_cancellation(
    tpl_sl: np.ndarray,
    seg_sl: np.ndarray,
    fir_half_taps: int,
    reg_eye: np.ndarray,
) -> np.ndarray:
    """Estimate aligned multi-channel loop bed via low-memory lag FIR solver."""
    est_ch = np.zeros_like(seg_sl)
    for ch in range(seg_sl.shape[1]):
        est_ch[:, ch] = _solve_lag_fir_filter(
            tpl_sl[:, ch], seg_sl[:, ch], fir_half_taps, reg_eye
        )
    return est_ch


def cancel_exact_hardware_loop(
    audio: np.ndarray,
    sample_rate: int = 44100,
    min_loop_sec: float = 4.0,
    max_loop_sec: float = 20.0,
    min_cycle_corr: float = 0.15,
    fir_half_taps: int = 24,
    residual_wiener_floor: float = 0.22,
    preserve_loop_build_intro: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Cancel a hardware looper pedal recording via phase-locked FIR subtraction.

    Detects when Cycle 0 ``[0, T_loop)`` is a repeating hardware loop buffer played
    back in phase across subsequent cycles, fits a regularized per-channel FIR
    filter on each active cycle (automatically bypassing stopped-loop bridge cycles),
    and applies gentle STFT residual cleanup.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, dict[str, object]]
        ``(lead_foreground_audio, reconstructed_loop_audio, report)``.
    """
    from scipy.signal import fftconvolve

    is_1d = audio.ndim == 1
    channels_last = (
        (not is_1d) and audio.shape[-1] <= 2 and audio.shape[0] > audio.shape[-1]
    )
    if is_1d:
        wav = audio[:, None].astype(np.float32, copy=False)
    elif channels_last:
        wav = audio.astype(np.float32, copy=False)
    else:
        wav = audio.T.astype(np.float32, copy=False)

    n_samples, n_ch = wav.shape
    mono = _to_mono_np(wav)
    if n_samples < int((min_loop_sec * 2.2) * sample_rate):
        return audio.copy(), np.zeros_like(audio), {"loop_detected": False}

    hop_len = max(512, int(round(sample_rate * 0.046)))
    chroma = librosa.feature.chroma_cqt(y=mono, sr=sample_rate, hop_length=hop_len)
    norms = np.linalg.norm(chroma, axis=0, keepdims=True) + 1e-8
    c_norm = chroma / norms
    hop_sec = float(hop_len) / float(sample_rate)

    best_sim = -1.0
    approx_period_sec = 0.0
    for lag_sec in np.arange(
        min_loop_sec, min(max_loop_sec, (n_samples / sample_rate) * 0.48), 0.1
    ):
        lag_frames = int(round(float(lag_sec) / hop_sec))
        if 0 < lag_frames < c_norm.shape[1] - 4:
            frame_sims = np.sum(
                c_norm[:, :-lag_frames] * c_norm[:, lag_frames:], axis=0
            )
            sim = float(np.percentile(frame_sims, 75))
            if sim > best_sim:
                best_sim = sim
                approx_period_sec = float(lag_sec)

    if best_sim < 0.50 or approx_period_sec <= 0.0:
        return (
            audio.copy(),
            np.zeros_like(audio),
            {
                "loop_detected": False,
                "best_chroma_sim": round(best_sim, 4),
            },
        )

    c0_start = int(0.10 * sample_rate)
    c0_end = min(n_samples, int((approx_period_sec - 0.15) * sample_rate))
    tpl_mono = mono[c0_start:c0_end]
    tpl_norm = float(np.linalg.norm(tpl_mono)) + 1e-12
    refined_periods: list[float] = []

    for k in range(1, 16):
        nom = int(round(c0_start + k * approx_period_sec * sample_rate))
        s_lo = max(0, nom - int(0.45 * sample_rate))
        s_hi = min(n_samples, nom + len(tpl_mono) + int(0.45 * sample_rate))
        if s_hi - s_lo <= len(tpl_mono) + 10:
            break
        seg = mono[s_lo:s_hi]
        corr = fftconvolve(seg, tpl_mono[::-1], mode="valid")
        idx = int(np.argmax(np.abs(corr)))
        ex = s_lo + idx
        matched = mono[ex : ex + len(tpl_mono)]
        nc = float(
            np.dot(tpl_mono, matched)
            / (tpl_norm * (float(np.linalg.norm(matched)) + 1e-12))
        )
        if nc >= min_cycle_corr:
            refined_periods.append((ex - c0_start) / float(sample_rate * k))

    if not refined_periods:
        return (
            audio.copy(),
            np.zeros_like(audio),
            {
                "loop_detected": False,
                "best_chroma_sim": round(best_sim, 4),
                "reason": "no_phase_coherent_cycles",
            },
        )

    period_sec = float(np.median(refined_periods))
    period_samples = int(round(period_sec * sample_rate))
    tpl_stereo = wav[:period_samples].copy()
    loop_rec = np.zeros_like(wav)
    lead_wave = wav.copy()
    loop_rec[:period_samples] = tpl_stereo
    lead_wave[:period_samples] = 0.0

    max_cycles = max(32, int(math.ceil(n_samples / float(max(1, period_samples)))) + 2)
    coarse_cycles: list[tuple[int, int, np.ndarray]] = []
    for k in range(0, max_cycles):
        nom_start = k * period_samples
        if nom_start + period_samples > n_samples:
            break
        if k == 0:
            coarse_cycles.append((0, 0, wav[:period_samples]))
            continue
        s_lo = max(0, nom_start - 800)
        s_hi = min(n_samples, nom_start + period_samples + 800)
        if s_hi - s_lo < period_samples + 4:
            break
        seg_m = np.mean(wav[s_lo:s_hi], axis=1)
        ref_m = np.mean(tpl_stereo, axis=1)
        corr = fftconvolve(seg_m, ref_m[::-1], mode="valid")
        ex = s_lo + int(np.argmax(np.abs(corr)))
        if ex + period_samples <= n_samples:
            seg_c = wav[ex : ex + period_samples]
            sm = np.mean(seg_c, axis=1)
            nc = float(
                np.dot(ref_m, sm)
                / ((float(np.linalg.norm(ref_m)) * float(np.linalg.norm(sm))) + 1e-12)
            )
            if nc >= min_cycle_corr:
                coarse_cycles.append((k, ex, seg_c))

    stacked_layers_detected = False
    build_cycles: list[int] = [0]
    if len(coarse_cycles) >= 5:
        later_segs = [seg for k, _, seg in coarse_cycles if k >= 2]
        if len(later_segs) >= 3:
            cand_med = np.median(np.stack(later_segs, axis=0), axis=0).astype(
                np.float32
            )
            med_m = np.mean(cand_med, axis=1)
            c0_m = np.mean(tpl_stereo, axis=1)
            med_norm = float(np.linalg.norm(med_m)) + 1e-12
            c0_norm = float(np.linalg.norm(c0_m)) + 1e-12
            med_corrs = [
                float(np.dot(med_m, np.mean(seg, axis=1)))
                / (med_norm * (float(np.linalg.norm(np.mean(seg, axis=1))) + 1e-12))
                for seg in later_segs
            ]
            c0_corrs = [
                float(np.dot(c0_m, np.mean(seg, axis=1)))
                / (c0_norm * (float(np.linalg.norm(np.mean(seg, axis=1))) + 1e-12))
                for seg in later_segs
            ]
            if float(np.mean(med_corrs)) > float(np.mean(c0_corrs)) + 0.10:
                stacked_layers_detected = True
                tpl_stereo = cand_med
                fine_stack: list[np.ndarray] = []
                for k, ex_old, _ in coarse_cycles:
                    if k < 2:
                        continue
                    s_lo = max(0, ex_old - 800)
                    s_hi = min(n_samples, ex_old + period_samples + 800)
                    if s_hi - s_lo < period_samples + 4:
                        continue
                    corr = fftconvolve(
                        np.mean(wav[s_lo:s_hi], axis=1), med_m[::-1], mode="valid"
                    )
                    ex_new = s_lo + int(np.argmax(np.abs(corr)))
                    if ex_new + period_samples <= n_samples:
                        fine_stack.append(wav[ex_new : ex_new + period_samples])
                if len(fine_stack) >= 3:
                    tpl_stereo = np.median(np.stack(fine_stack, axis=0), axis=0).astype(
                        np.float32
                    )
                    med_m = np.mean(tpl_stereo, axis=1)
                    med_norm = float(np.linalg.norm(med_m)) + 1e-12
                prev_coarse_seg = wav[:period_samples]
                for k, ex_k, seg_k in coarse_cycles:
                    if k == 0 or k > 4:
                        continue
                    sk_m = np.mean(seg_k, axis=1)
                    nc_full = float(np.dot(med_m, sk_m)) / (
                        med_norm * (float(np.linalg.norm(sk_m)) + 1e-12)
                    )
                    m_cmp = min(len(seg_k), len(prev_coarse_seg))
                    ovd_k = seg_k[:m_cmp] - prev_coarse_seg[:m_cmp]
                    rms_seg_k = float(
                        np.sqrt(np.mean(np.square(seg_k[:m_cmp])) + 1e-12)
                    )
                    rms_ovd_k = float(np.sqrt(np.mean(np.square(ovd_k)) + 1e-12))
                    has_new_layer = rms_ovd_k >= 0.16 * rms_seg_k
                    if nc_full < 0.75 or (nc_full > 0.94 and has_new_layer):
                        build_cycles.append(k)
                        loop_rec[ex_k : ex_k + period_samples] = seg_k
                        lead_wave[ex_k : ex_k + period_samples] = 0.0
                        prev_coarse_seg = seg_k
                    else:
                        break

    active_cycles: list[int] = []
    stopped_cycles: list[int] = []
    n_taps = 2 * fir_half_taps + 1
    reg_eye = 5e-4 * np.eye(n_taps, dtype=np.float64)

    for k in range(1, max_cycles):
        if k in build_cycles:
            continue
        nom_start = k * period_samples
        if nom_start >= n_samples:
            break
        seg_len = min(period_samples, n_samples - nom_start)
        if seg_len < sample_rate:
            break
        s_lo = max(0, nom_start - 500)
        s_hi = min(n_samples, nom_start + seg_len + 500)
        tpl_m = np.mean(tpl_stereo[:seg_len], axis=1)
        seg_m = np.mean(wav[s_lo:s_hi], axis=1)
        corr = fftconvolve(seg_m, tpl_m[::-1], mode="valid")
        exact_start = s_lo + int(np.argmax(np.abs(corr)))
        actual_len = min(seg_len, n_samples - exact_start)
        tpl_sl = tpl_stereo[:actual_len]
        seg_sl = wav[exact_start : exact_start + actual_len]
        tm2 = np.mean(tpl_sl, axis=1)
        sm2 = np.mean(seg_sl, axis=1)
        nc = float(
            np.dot(tm2, sm2)
            / ((float(np.linalg.norm(tm2)) * float(np.linalg.norm(sm2))) + 1e-12)
        )
        if nc < min_cycle_corr:
            stopped_cycles.append(k)
            continue
        active_cycles.append(k)
        est_ch = _apply_loop_fir_cancellation(tpl_sl, seg_sl, fir_half_taps, reg_eye)

        fade = min(int(0.015 * sample_rate), actual_len // 4)
        env = np.ones((actual_len, 1), dtype=np.float32)
        env[:fade, 0] = np.linspace(0.0, 1.0, fade)
        env[-fade:, 0] = np.linspace(1.0, 0.0, fade)
        est_ch *= env
        loop_rec[exact_start : exact_start + actual_len] = est_ch
        lead_wave[exact_start : exact_start + actual_len] = seg_sl - est_ch

    lead_clean = np.zeros_like(lead_wave)
    for ch in range(n_ch):
        d_res = librosa.stft(lead_wave[:, ch], n_fft=2048, hop_length=512)
        d_loop = librosa.stft(loop_rec[:, ch], n_fft=2048, hop_length=512)
        mag_res = np.abs(d_res)
        noise = residual_wiener_floor * np.abs(d_loop)
        mask = np.maximum(0.0, mag_res**2 - noise**2) / (mag_res**2 + 1e-12)
        lead_clean[:, ch] = librosa.istft(
            d_res * mask, hop_length=512, length=n_samples
        ).astype(np.float32)
    build_layer_windows: list[dict[str, object]] = []
    if preserve_loop_build_intro:
        lead_clean[:period_samples] = wav[:period_samples]
        build_layer_windows.append(
            {
                "cycle": 0,
                "start_sec": 0.0,
                "end_sec": round(period_sec, 4),
                "layer": "loop_build_rhythm",
                "label": "Loop Build: Layer 1 (Rhythm / Chords)",
            }
        )
        cycle_lookup = {k_c: (ex_c, seg_c) for k_c, ex_c, seg_c in coarse_cycles}
        prev_seg = wav[:period_samples]
        for k_b in build_cycles:
            if k_b == 0 or k_b not in cycle_lookup:
                continue
            ex_b, seg_b = cycle_lookup[k_b]
            m_len = min(len(seg_b), len(prev_seg), n_samples - ex_b)
            if m_len <= 0:
                continue
            overdub = (seg_b[:m_len] - prev_seg[:m_len]).astype(np.float32)
            rms_seg = float(np.sqrt(np.mean(np.square(seg_b[:m_len])) + 1e-12))
            rms_ovd = float(np.sqrt(np.mean(np.square(overdub)) + 1e-12))
            if rms_ovd >= 0.16 * rms_seg:
                lead_clean[ex_b : ex_b + m_len] = overdub
                role = "loop_build_bass" if k_b == 1 else "loop_build_rhythm"
            else:
                lead_clean[ex_b : ex_b + m_len] = seg_b[:m_len]
                role = "loop_build_rhythm"
            build_layer_windows.append(
                {
                    "cycle": int(k_b),
                    "start_sec": round(ex_b / float(sample_rate), 4),
                    "end_sec": round((ex_b + m_len) / float(sample_rate), 4),
                    "layer": role,
                    "label": (
                        f"Loop Build: Layer {k_b + 1} "
                        f"({'Bass / Overdub' if role == 'loop_build_bass' else 'Rhythm / Overdub'})"
                    ),
                }
            )
            prev_seg = seg_b
    else:
        lead_clean[: period_samples * len(build_cycles)] = 0.0

    report: dict[str, object] = {
        "loop_detected": True,
        "loop_period_sec": round(period_sec, 5),
        "best_chroma_sim": round(best_sim, 4),
        "stacked_layers_detected": stacked_layers_detected,
        "build_cycles": build_cycles,
        "build_layer_windows": build_layer_windows,
        "active_loop_cycles": active_cycles,
        "stopped_loop_cycles": stopped_cycles,
    }
    if is_1d:
        return lead_clean[:, 0], loop_rec[:, 0], report
    if channels_last:
        return lead_clean, loop_rec, report
    return lead_clean.T, loop_rec.T, report


def phase_safe_stereo_to_mono(
    audio: np.ndarray,
    sample_rate: int = 44100,
) -> tuple[np.ndarray, dict[str, object]]:
    """Collapse stereo audio to mono without destructive out-of-phase guitar cancellation.

    When double-tracked guitars are panned or out of phase (Pearson r < 0.25), naive
    (L + R) / 2 downmixing destroys fundamentals and transients before TART sees them.
    Anti-phase pairs (r < -0.25) invert R cleanly; uncorrelated wide-panned pairs use
    STFT stereo-power magnitude with dominant-channel phase.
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
        n_fft = 2048 if sample_rate >= 32000 else 1024
        hop = n_fft // 4
        sl = librosa.stft(left, n_fft=n_fft, hop_length=hop)
        sr_stft = librosa.stft(right, n_fft=n_fft, hop_length=hop)
        mag_l = np.abs(sl)
        mag_r = np.abs(sr_stft)
        power_mag = np.sqrt(0.5 * (mag_l * mag_l + mag_r * mag_r))
        cross_f = np.sum(sl * np.conj(sr_stft), axis=1, keepdims=True)
        rot = np.where(
            np.abs(cross_f) > 1e-12,
            cross_f / (np.abs(cross_f) + 1e-12),
            1.0 + 0.0j,
        )
        aligned_sum = sl + rot * sr_stft
        dom_phase = np.where(
            np.abs(aligned_sum) > 1e-8,
            np.angle(aligned_sum),
            np.where(mag_l >= mag_r, np.angle(sl), np.angle(sr_stft)),
        )
        mono = librosa.istft(
            power_mag * np.exp(1j * dom_phase),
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


def prepare_phase_safe_mono_wav(
    input_wav: str | Path,
    output_wav: str | Path,
) -> tuple[Path, dict[str, object]]:
    """Write a phase-safe mono WAV from a stereo or mono source file for TART."""
    src_path = Path(input_wav)
    dst_path = Path(output_wav)
    data, sr = sf.read(str(src_path), dtype="float32")
    mono, report = phase_safe_stereo_to_mono(data, sample_rate=int(sr))
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_path), mono, int(sr))
    return dst_path, report


def discover_roformer_guitar_checkpoint(
    search_dirs: list[Path] | tuple[Path, ...] | None = None,
) -> Path | None:
    """Return the first installed BS-RoFormer or Mel-Band RoFormer guitar checkpoint."""
    if search_dirs is None:
        from src.config import resolve_model_search_dirs

        search_dirs = resolve_model_search_dirs("guitar-separation")
    for root in search_dirs:
        if not root.is_dir():
            continue
        for candidate in sorted(root.rglob("*")):
            if not candidate.is_file():
                continue
            name = candidate.name.lower()
            if (
                candidate.suffix.lower() in (".ckpt", ".pth", ".onnx", ".safetensors")
                and ("roformer" in name or "bs_roformer" in name)
                and ("guitar" in name or "6stem" in name or "sw" in name)
            ):
                return candidate
    return None


def collect_roformer_stems_map(
    output_paths: list[Path], out_dir: Path
) -> dict[str, str]:
    """Map recognised Roformer outputs to existing absolute stem paths."""
    stems_map: dict[str, str] = {}
    for raw_path in output_paths:
        resolved = raw_path if raw_path.is_file() else (out_dir / raw_path.name)
        if not resolved.is_file():
            continue
        low = resolved.name.lower()
        for stem_name in ("guitar", "bass", "drums", "vocals", "piano", "other"):
            if f"({stem_name})" in low or f"_{stem_name}." in low:
                stems_map[stem_name] = str(resolved.resolve())
                break
    return stems_map


def separate_guitar_stem_with_roformer_if_available(
    mix_wav: str | Path,
    output_dir: str | Path,
    *,
    checkpoint_path: Path | None = None,
    force: bool = False,
    timeout_seconds: int = 3600,
) -> tuple[Path | None, dict[str, object]]:
    """Run BS-RoFormer / Mel-Band RoFormer guitar isolation when installed locally."""
    ckpt = checkpoint_path or discover_roformer_guitar_checkpoint()
    if ckpt is None:
        return None, {
            "backend": "unavailable",
            "reason": "no_local_roformer_guitar_checkpoint",
        }
    import json
    import logging
    import subprocess
    import sys
    from tempfile import TemporaryDirectory

    from src.config import get_env
    from src.pipeline.stem_cache import (
        compare_source,
        file_digest,
        source_binding,
        source_record,
    )

    external = get_env("SEPARATOR_PYTHON")
    interpreter = Path(external or sys.executable)
    if external and (not interpreter.is_absolute() or not interpreter.is_file()):
        raise ValueError("SEPARATOR_PYTHON must point to an installed interpreter")
    src_path = Path(mix_wav).resolve()
    worker = Path(__file__).with_name("separator_worker.py")
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = out_dir / "separation.json"
    config = ckpt.with_suffix(".yaml")

    def runner() -> dict[str, str]:
        result = json.loads(
            subprocess.check_output(
                [str(interpreter), "-I", str(worker), "--identity"],
                timeout=30,
            )
        )
        if not isinstance(result, dict) or (
            result
            and not all(
                result.get(key)
                for key in ("package", "sources", "python", "executable")
            )
        ):
            raise ValueError("Invalid separator identity")
        return result

    runtime = runner()
    if not runtime:
        if external:
            raise ValueError("SEPARATOR_PYTHON lacks audio-separator")
        return None, {
            "backend": "unavailable",
            "reason": "audio_separator_not_installed",
        }
    source = source_record(src_path)

    def identity(environment: dict[str, str]) -> dict[str, object]:
        return dict(
            pcm=source["pcm_sha256"],
            model_filename=ckpt.name,
            checkpoint=file_digest(ckpt),
            config=file_digest(config) if config.is_file() else "",
            worker=file_digest(worker),
            package=environment.get("package"),
            runtime=environment,
            interpreter=str(interpreter),
        )

    inputs = identity(runtime)
    source_info = sf.info(src_path)

    def verify_inputs() -> None:
        if (
            identity(runner()) != inputs
            or file_digest(src_path) != source["file_sha256"]
        ):
            raise ValueError("Source or separator changed during RoFormer processing")

    def evidence(paths: dict[str, str], directory: Path) -> dict[str, str]:
        required = {"guitar", "vocals", "bass", "drums", "other", "piano"}
        if "guitar" not in paths or (
            "sw" in ckpt.stem.lower() and set(paths) != required
        ):
            raise ValueError("Incomplete RoFormer outputs")
        if len(set(paths.values())) != len(paths):
            raise ValueError("Duplicate RoFormer outputs")
        for role, path in paths.items():
            item = Path(path)
            if (
                item.parent != directory
                or item.resolve(strict=True) != item
                or item.stat().st_nlink != 1
                or item.suffix.lower() != ".wav"
                or collect_roformer_stems_map([item], directory) != {role: path}
            ):
                raise ValueError("Invalid RoFormer output binding")
            info = sf.info(path)
            if (
                info.samplerate != source_info.samplerate
                or info.frames != source_info.frames
                or info.frames <= 0
                or info.channels != 2
            ):
                raise ValueError(
                    "RoFormer changed the recording timeline or channel count"
                )
        return {key: file_digest(path) for key, path in paths.items()}

    cached = False
    reason = "missing or invalid receipt"
    try:
        prior = json.loads(receipt.read_bytes())
        stems = prior["files"]
        compatible, reason = compare_source(
            source, prior.get("source"), prior.get("source_sha256")
        )
        if force:
            reason = "forced"
        elif compatible:
            if prior["inputs"] != inputs:
                reason = "separator changed"
            elif evidence(stems, out_dir) != prior["hashes"]:
                reason = "stem changed"
            else:
                cached = True
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        reason = "missing or invalid evidence"
    if cached:
        verify_inputs()
    logging.getLogger(__name__).info(
        "RoFormer cache %s: %s file=%s pcm=%s",
        "hit" if cached else "miss",
        reason,
        source["file_sha256"],
        source["pcm_sha256"],
    )
    if not cached:
        with TemporaryDirectory(dir=out_dir) as folder:
            stage = Path(folder)
            subprocess.run(
                [
                    str(interpreter),
                    "-I",
                    str(worker),
                    str(src_path),
                    str(ckpt.resolve()),
                    str(stage),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                timeout=timeout_seconds,
            )
            names = json.loads((stage / "outputs.json").read_bytes())
            outputs = [stage / Path(name).name for name in names]
            fresh = collect_roformer_stems_map(outputs, stage)
            hashes = evidence(fresh, stage)
            verify_inputs()
            stems = {
                key: str(out_dir / Path(value).name) for key, value in fresh.items()
            }
            staged = stage / "separation.json"
            staged.write_text(
                json.dumps(
                    dict(
                        inputs=inputs,
                        files=stems,
                        hashes=hashes,
                        source=source,
                        source_sha256=source_binding(source),
                    )
                ),
                encoding="utf-8",
            )
            receipt.unlink(missing_ok=True)
            for key, value in fresh.items():
                Path(value).replace(stems[key])
            if evidence(stems, out_dir) != hashes:
                raise ValueError("RoFormer outputs changed during publication")
            staged.replace(receipt)
    return Path(stems["guitar"]), dict(
        backend="bs_roformer",
        checkpoint=str(ckpt),
        cached=cached,
        stems_map=stems,
        outputs=list(stems.values()),
        separator_version=runtime["package"],
    )
