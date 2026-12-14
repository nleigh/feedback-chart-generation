"""Spectral CQT, physical string inharmonicity, stereo spatial profile, and tuning/capo DSP."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from src.ml.tab_note_utils import STANDARD_OPEN_MIDI as STANDARD_OPEN_MIDI

STRING_BASE_INHARMONICITY_B0: tuple[float, ...] = (
    0.00018,
    0.00015,
    0.00013,
    0.00011,
    0.00007,
    0.00005,
)

COMMON_GUITAR_TUNINGS: dict[str, tuple[int, ...]] = {
    "E Standard": (40, 45, 50, 55, 59, 64),
    "Drop D": (38, 45, 50, 55, 59, 64),
    "Eb Standard": (39, 44, 49, 54, 58, 63),
    "Drop C#": (37, 44, 49, 54, 58, 63),
    "D Standard": (38, 43, 48, 53, 57, 62),
    "Drop C": (36, 43, 48, 53, 57, 62),
}

_STEREO_CQT_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, float]] = {}


def _as_channels_first(audio: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D audio array to ``(channels, samples)`` float32."""
    arr = audio.astype(np.float32, copy=False)
    if arr.ndim == 1:
        return arr[np.newaxis, :]
    if arr.shape[0] <= 2 and arr.shape[0] < arr.shape[-1]:
        return arr
    return arr.T


def phase_safe_stereo_to_mono(audio: np.ndarray) -> np.ndarray:
    """Downmix 1D/2D audio to 1D float32 mono without cancelling ``L ≈ -R`` stems."""
    ch = _as_channels_first(audio)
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


def _power_rfft_spectrum(channels_seg: np.ndarray, window: np.ndarray) -> np.ndarray:
    """Compute phase-cancellation-immune RMS magnitude spectrum across stereo channels."""
    win_len = len(window)
    n_ch = channels_seg.shape[0]
    padded = np.zeros((n_ch, win_len), dtype=np.float32)
    copy_len = min(win_len, channels_seg.shape[1])
    if copy_len > 0:
        padded[:, :copy_len] = channels_seg[:, :copy_len]
    specs = np.abs(np.fft.rfft(padded * window[np.newaxis, :], axis=-1)) / (
        win_len / 2.0
    )
    return np.sqrt(np.mean(np.square(specs, dtype=np.float64), axis=0)).astype(
        np.float32
    )


def _stereo_rms_db(channels_seg: np.ndarray) -> float:
    """Compute stereo power RMS level in dBFS."""
    if channels_seg.size == 0:
        return -100.0
    rms = float(np.sqrt(np.mean(np.square(channels_seg, dtype=np.float64)) + 1e-12))
    return 20.0 * math.log10(rms + 1e-12)


def _stereo_spatial_profile(channels_seg: np.ndarray) -> tuple[float, float]:
    """Compute stereo pan azimuth in [-1, 1] and inter-channel phase coherence in [-1, 1]."""
    if channels_seg.size == 0 or channels_seg.shape[0] < 2:
        return 0.0, 1.0
    left = channels_seg[0].astype(np.float64, copy=False)
    right = channels_seg[1].astype(np.float64, copy=False)
    e_left = float(np.sum(np.square(left)))
    e_right = float(np.sum(np.square(right)))
    total_e = e_left + e_right
    if total_e <= 1e-12:
        return 0.0, 1.0
    pan = (e_right - e_left) / total_e
    denom = math.sqrt(e_left * e_right)
    coherence = float(np.sum(left * right)) / denom if denom > 1e-12 else 0.0
    return round(max(-1.0, min(1.0, pan)), 4), round(max(-1.0, min(1.0, coherence)), 4)


def expected_string_inharmonicity(string_idx: int, fret: int) -> float:
    """Return Fletcher's expected string inharmonicity ``B(s, f) = B0(s) * 2^(f / 6)``."""
    s_clamped = max(0, min(len(STRING_BASE_INHARMONICITY_B0) - 1, int(string_idx)))
    f_clamped = max(0, min(24, int(fret)))
    return float(STRING_BASE_INHARMONICITY_B0[s_clamped] * (2.0 ** (f_clamped / 6.0)))


def estimate_note_inharmonicity(
    channels_seg: np.ndarray,
    sample_rate: int,
    f0_hz: float,
    max_partial: int = 8,
) -> float:
    """Estimate the physical string inharmonicity coefficient ``B`` from partial stretching."""
    return measure_inharmonicity(channels_seg, sample_rate, f0_hz, max_partial)[
        "coefficient"
    ]


def measure_inharmonicity(
    channels_seg: np.ndarray,
    sample_rate: int,
    f0_hz: float,
    max_partial: int = 8,
) -> dict[str, Any]:
    """Estimate the physical string inharmonicity coefficient ``B`` from partial stretching."""

    def report(
        value: float = 0.0, partials: int = 0, residual: float | None = None
    ) -> dict[str, Any]:
        return dict(
            coefficient=value,
            usable_partials=partials,
            median_absolute_deviation=residual,
        )

    if (
        channels_seg.ndim != 2
        or not math.isfinite(f0_hz)
        or not np.isfinite(channels_seg).all()
    ):
        return report()
    if channels_seg.size == 0 or f0_hz <= 40.0 or f0_hz >= sample_rate * 0.20:
        return report()
    channels_seg = channels_seg[:, :65536]
    seg_len = channels_seg.shape[1]
    if seg_len < 256:
        return report()

    n_fft = max(8192, 1 << int(math.ceil(math.log2(max(seg_len * 2, 8192)))))
    n_fft = min(n_fft, 131072 if seg_len > 32768 else 32768)
    win = np.hanning(seg_len).astype(np.float32)
    padded = np.zeros((channels_seg.shape[0], n_fft), dtype=np.float32)
    padded[:, :seg_len] = channels_seg * win[np.newaxis, :]
    specs = np.abs(np.fft.rfft(padded, axis=-1))
    power_spec = np.sqrt(np.mean(np.square(specs, dtype=np.float64), axis=0))
    bin_hz = float(sample_rate) / float(n_fft)

    def _refined_peak_hz(target_hz: float, search_ratio: float) -> tuple[float, float]:
        lo_bin = max(1, int(math.floor(target_hz * (1.0 - search_ratio) / bin_hz)))
        hi_bin = min(
            len(power_spec) - 2,
            int(math.ceil(target_hz * (1.0 + search_ratio) / bin_hz)),
        )
        if hi_bin <= lo_bin:
            return target_hz, 0.0
        local = power_spec[lo_bin : hi_bin + 1]
        rel_idx = int(np.argmax(local))
        k = lo_bin + rel_idx
        peak_amp = float(power_spec[k])
        if 0 < k < len(power_spec) - 1 and peak_amp > 1e-9:
            alpha = math.log(float(power_spec[k - 1]) + 1e-12)
            beta = math.log(peak_amp + 1e-12)
            gamma = math.log(float(power_spec[k + 1]) + 1e-12)
            denom = alpha - 2.0 * beta + gamma
            shift = 0.5 * (alpha - gamma) / denom if abs(denom) > 1e-9 else 0.0
            shift = max(-0.5, min(0.5, shift))
            return (float(k) + shift) * bin_hz, peak_amp
        return float(k) * bin_hz, peak_amp

    f1_est, amp1 = _refined_peak_hz(f0_hz, search_ratio=0.025)
    if amp1 <= 1e-7 or f1_est <= 0.0:
        return report()

    b_estimates: list[float] = []
    b_weights: list[float] = []
    for n in range(2, max_partial + 1):
        nominal = float(n) * f1_est
        if nominal >= sample_rate * 0.46:
            break
        fn_est, amp_n = _refined_peak_hz(nominal * 1.004, search_ratio=0.028)
        if amp_n < amp1 * 0.035:
            continue
        ratio_sq = (fn_est / (float(n) * f1_est)) ** 2
        b_n = (ratio_sq - 1.0) / float(n * n - 1)
        if 0.0 <= b_n <= 0.008:
            b_estimates.append(b_n)
            b_weights.append(float(n * n - 1) * (amp_n / amp1))

    if not b_estimates:
        return report()
    if len(b_estimates) <= 2:
        return report(
            round(float(np.average(b_estimates, weights=b_weights)), 7),
            len(b_estimates),
        )
    med = float(np.median(b_estimates))
    inliers = [
        (b_val, w_val)
        for b_val, w_val in zip(b_estimates, b_weights)
        if abs(b_val - med) <= max(0.00025, 0.75 * med)
    ]
    if not inliers:
        return report(round(med, 7))
    vals, wts = zip(*inliers)
    return report(
        round(float(np.average(vals, weights=wts)), 7),
        len(vals),
        float(np.median(np.abs(np.array(vals) - med))),
    )


def compute_stereo_cqt_and_flux(
    audio: np.ndarray,
    sample_rate: int,
    fmin_midi: int = 36,
    n_bins: int = 60,
    hop_length: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute stereo-power CQT magnitude in dB and RMS broadband onset flux."""
    import librosa

    if audio.size == 0:
        return (
            np.full((n_bins, 1), -60.0, dtype=np.float32),
            np.zeros(1, dtype=np.float32),
            float(hop_length) / 22050.0,
        )
    flat = audio.ravel()
    n_el = int(flat.size)
    stride = max(1, n_el // 8192)
    sampled = np.ascontiguousarray(flat[::stride], dtype=np.float32)
    sample_digest = hashlib.blake2b(sampled.tobytes(), digest_size=16).digest()
    cache_key = (
        tuple(int(d) for d in audio.shape),
        int(sample_rate),
        int(fmin_midi),
        int(n_bins),
        int(hop_length),
        round(float(flat[0]), 6),
        round(float(flat[n_el // 2]), 6),
        round(float(flat[-1]), 6),
        sample_digest,
    )
    cached = _STEREO_CQT_CACHE.get(cache_key)
    if cached is not None:
        return cached

    ch_audio = _as_channels_first(audio)
    target_sr = 22050
    y_ch = (
        librosa.resample(ch_audio, orig_sr=sample_rate, target_sr=target_sr)
        if int(sample_rate) != target_sr
        else ch_audio
    )
    cqt_ch = np.abs(
        librosa.cqt(
            y_ch,
            sr=target_sr,
            hop_length=hop_length,
            fmin=librosa.midi_to_hz(fmin_midi),
            n_bins=n_bins,
        )
    )
    mag = np.sqrt(np.mean(np.square(cqt_ch), axis=0))
    db = librosa.amplitude_to_db(mag, ref=max(float(mag.max()), 1e-6), top_db=60)
    flux = np.sqrt(
        np.mean(
            np.square(
                [
                    librosa.onset.onset_strength(
                        y=ch, sr=target_sr, hop_length=hop_length
                    )
                    for ch in y_ch
                ]
            ),
            axis=0,
        )
    )
    res = (
        db.astype(np.float32),
        flux.astype(np.float32),
        float(hop_length) / float(target_sr),
    )
    if len(_STEREO_CQT_CACHE) >= 8:
        _STEREO_CQT_CACHE.pop(next(iter(_STEREO_CQT_CACHE)))
    _STEREO_CQT_CACHE[cache_key] = res
    return res


def _cqt_and_flux_note_metrics(
    db: np.ndarray,
    flux: np.ndarray,
    hop_sec: float,
    t: float,
    d: float,
    midi: int,
    fmin_midi: int = 36,
) -> tuple[float, float, float, float]:
    """Measure (note_ridge_db, sim_peak_db, cqt_rise_db, flux_ratio) for one note."""
    b = int(midi) - int(fmin_midi)
    if not (0 <= b < db.shape[0]) or db.shape[1] < 2:
        return -60.0, -60.0, 0.0, 0.0
    f0 = max(0, int(round((t + 0.012) / hop_sec)))
    f1 = min(
        db.shape[1], max(f0 + 3, int(round((t + min(max(d, 0.06), 0.14)) / hop_sec)))
    )
    seg = db[b, f0:f1]
    note_db = float(np.percentile(seg, 75)) if seg.size else -60.0
    frame_peaks = np.max(db[:, f0:f1], axis=0) if f1 > f0 else np.array([-60.0])
    sim_peak_db = float(np.percentile(frame_peaks, 75))
    p0 = max(0, int(round((t - 0.085) / hop_sec)))
    p1 = max(p0 + 1, int(round((t - 0.020) / hop_sec)))
    pre_db = float(np.median(db[b, p0:p1])) if p1 > p0 else -60.0
    c_idx = max(0, min(len(flux) - 1, int(round(t / hop_sec))))
    local_pk = float(np.max(flux[max(0, c_idx - 4) : min(len(flux), c_idx + 5)]))
    bg_med = (
        float(np.median(flux[max(0, c_idx - 70) : min(len(flux), c_idx + 70)])) + 0.15
    )
    return note_db, sim_peak_db, note_db - pre_db, local_pk / bg_med


def detect_tuning_and_capo_from_audio(
    audio: np.ndarray,
    sample_rate: int,
    notes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Estimate likely guitar tuning and capo from low fundamental energy and pitches."""
    if audio.size == 0:
        return {
            "tuning_name": "E Standard",
            "open_midi": list(STANDARD_OPEN_MIDI),
            "tuning_offsets": [0, 0, 0, 0, 0, 0],
            "capo": 0,
            "lowest_persistent_midi": 40,
            "confidence": 0.5,
        }

    db, _flux, _hop = compute_stereo_cqt_and_flux(
        audio, sample_rate, fmin_midi=34, n_bins=36, hop_length=256
    )
    bin_p90 = {34 + i: float(np.percentile(db[i], 90)) for i in range(18)}
    note_pitches = (
        [int(n.get("midi", 40)) for n in notes if "midi" in n] if notes else []
    )
    e2_db = bin_p90.get(40, -60.0)
    eb2_db = bin_p90.get(39, -60.0)
    d2_db = bin_p90.get(38, -60.0)
    cs2_db = bin_p90.get(37, -60.0)
    c2_db = bin_p90.get(36, -60.0)

    if note_pitches:
        n_total = len(note_pitches)
        min_count = 1 if n_total < 20 else max(3, int(round(0.02 * n_total)))
        persistent_pitches = [
            p
            for p in sorted(set(note_pitches))
            if sum(1 for x in note_pitches if x <= p) >= min_count
            and (p >= 40 or bin_p90.get(p, -60.0) >= max(-28.0, e2_db - 2.0))
        ]
        min_note_midi = persistent_pitches[0] if persistent_pitches else 40
    else:
        min_note_midi = 40

    tuning_name = "E Standard"
    lowest_midi = 40
    capo = 0
    conf = 0.70

    if min_note_midi <= 36 or (
        c2_db > -22.0 and c2_db >= e2_db + 3.0 and c2_db >= cs2_db + 1.5
    ):
        tuning_name = "Drop C"
        lowest_midi = 36
        conf = 0.72
    elif min_note_midi == 37 or (
        cs2_db > -22.0 and cs2_db >= e2_db + 3.0 and cs2_db >= d2_db + 1.5
    ):
        tuning_name = "Drop C#"
        lowest_midi = 37
        conf = 0.72
    elif min_note_midi == 38 or (
        d2_db > -21.0 and d2_db >= e2_db + 2.5 and d2_db >= eb2_db + 1.5
    ):
        g2_count = note_pitches.count(43)
        a2_count = note_pitches.count(45)
        has_g2_fourth = (
            g2_count >= 3
            and g2_count >= max(3, 2 * a2_count)
            and bin_p90.get(43, -60.0) >= bin_p90.get(45, -60.0) + 2.5
        )
        tuning_name = "D Standard" if has_g2_fourth else "Drop D"
        lowest_midi = 38
        conf = 0.80
    elif min_note_midi == 39 or (
        eb2_db > -22.0 and eb2_db >= e2_db + 3.0 and eb2_db >= d2_db + 1.5
    ):
        tuning_name = "Eb Standard"
        lowest_midi = 39
        conf = 0.78
    elif (
        len(note_pitches) >= 12
        and 41 <= min_note_midi <= 47
        and e2_db < -36.0
        and bin_p90.get(min_note_midi, -60.0) >= e2_db + 12.0
    ):
        capo = min_note_midi - 40
        lowest_midi = min_note_midi
        conf = 0.74

    open_midi = list(COMMON_GUITAR_TUNINGS[tuning_name])
    offsets = [open_midi[i] - STANDARD_OPEN_MIDI[i] for i in range(6)]
    return {
        "tuning_name": tuning_name,
        "open_midi": open_midi,
        "tuning_offsets": offsets,
        "capo": capo,
        "lowest_persistent_midi": lowest_midi,
        "low_bin_p90_db": {k: round(v, 1) for k, v in bin_p90.items() if 36 <= k <= 42},
        "confidence": round(conf, 2),
    }


def estimate_concert_pitch_cents(
    audio: np.ndarray,
    sample_rate: int,
    *,
    apply_threshold_cents: float = 30.0,
    min_concentration: float = 0.50,
) -> dict[str, Any]:
    """Estimate recording concert-pitch deviation from A=440 Hz in cents via FFT peaks."""
    default = {
        "cents": 0.0,
        "concentration": 0.0,
        "applied_cent_offset": 0.0,
        "tuning_pitch_hz": 440.0,
    }
    if audio.size == 0 or sample_rate <= 0:
        return default

    mono = phase_safe_stereo_to_mono(audio).astype(np.float64, copy=False)
    n_fft = 8192
    hop = 1024
    if len(mono) < n_fft:
        padded = np.zeros(n_fft, dtype=np.float64)
        padded[: len(mono)] = mono
        frames = [padded]
    else:
        frames = [mono[i : i + n_fft] for i in range(0, len(mono) - n_fft + 1, hop)]

    win = np.hanning(n_fft)
    bin_hz = float(sample_rate) / float(n_fft)
    lo_bin = max(2, int(math.floor(65.0 / bin_hz)))
    hi_bin = min(n_fft // 2 - 2, int(math.ceil(1200.0 / bin_hz)))
    if hi_bin <= lo_bin:
        return default

    peak_midis: list[float] = []
    for frame in frames:
        spec = np.abs(np.fft.rfft(frame * win))
        band = spec[lo_bin : hi_bin + 1]
        if band.size < 3:
            continue
        rel = int(np.argmax(band))
        pk = float(band[rel])
        med = float(np.median(band)) + 1e-12
        if pk < 1e-5 or pk / med < 6.0:
            continue
        k = lo_bin + rel
        a = math.log(float(spec[k - 1]) + 1e-12)
        b = math.log(pk + 1e-12)
        c = math.log(float(spec[k + 1]) + 1e-12)
        denom = a - 2.0 * b + c
        shift = (
            max(-0.5, min(0.5, 0.5 * (a - c) / denom)) if abs(denom) > 1e-12 else 0.0
        )
        freq_hz = (float(k) + shift) * bin_hz
        if freq_hz > 20.0:
            peak_midis.append(69.0 + 12.0 * math.log2(freq_hz / 440.0))

    if len(peak_midis) < 3:
        return default

    midi_arr = np.asarray(peak_midis, dtype=np.float64)
    z = complex(np.mean(np.exp(2j * np.pi * (midi_arr - np.round(midi_arr)))))
    cents = float(np.angle(z) / (2.0 * np.pi) * 100.0)
    conc = float(abs(z))
    apply_it = abs(cents) >= apply_threshold_cents and conc >= min_concentration
    applied = round(cents, 1) if apply_it else 0.0
    tuning_pitch = round(440.0 * (2.0 ** (applied / 1200.0)), 2) if apply_it else 440.0
    return {
        "cents": round(cents, 2),
        "concentration": round(conc, 3),
        "applied_cent_offset": applied,
        "tuning_pitch_hz": tuning_pitch,
    }
