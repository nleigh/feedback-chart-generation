"""RTX 5090 companion bass transcriber: LUFS gate, 2x F0, <400 Hz re-attacks, tunings to B0, pick index."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, sosfilt

from src.audio.loudness_lufs import compute_integrated_lufs
from src.ml.guitar_acoustics import phase_safe_stereo_to_mono
from src.ml.lead_tab_refiner import (
    compute_stereo_cqt_and_flux,
    sanitize_same_string_intervals,
    viterbi_decode_fretboard,
)
from src.ml.tab_note_utils import (
    STANDARD_OPEN_MIDI,
    note_dur as _note_dur,
    note_fret as _note_fret,
    note_pitch as _note_midi_safe,
    note_string as _note_string,
    note_time as _note_time,
)

BASS_STANDARD_OPEN_MIDI_6STR: tuple[int, ...] = (28, 33, 38, 43, 47, 52)
BASS_STANDARD_TUNING_OFFSETS_6STR: list[int] = [-12, -12, -12, -12, -12, -12]

# (name, 4-string open MIDI, tuning prior penalty)
BASS_TUNING_CANDIDATES: tuple[tuple[str, tuple[int, int, int, int], float], ...] = (
    ("E Standard", (28, 33, 38, 43), 0.0),
    ("Eb Standard", (27, 32, 37, 42), 0.6),
    ("Drop D", (26, 33, 38, 43), 0.7),
    ("D Standard", (26, 31, 36, 41), 1.1),
    ("Drop C#", (25, 32, 37, 42), 1.3),
    ("C# Standard", (25, 30, 35, 40), 1.5),
    ("Drop C", (24, 31, 36, 41), 1.6),
    ("C Standard", (24, 29, 34, 39), 1.9),
    ("Drop B", (23, 30, 35, 40), 2.1),
    ("B Standard", (23, 28, 33, 38), 2.3),
)

VALID_ALT_BASS_MODES: tuple[str, ...] = ("off", "bar", "half", "beat", "eighth")


def _signal_rms_dbfs(audio: np.ndarray) -> float:
    """Return absolute RMS level in dBFS for a 1D or 2D audio slice."""
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float64, copy=False)))))
    if rms <= 1e-12:
        return -120.0
    return float(20.0 * np.log10(rms))


def _max_window_rms_dbfs(
    mono: np.ndarray, sample_rate: int, window_sec: float = 1.0
) -> float:
    """Return the loudest fixed-window absolute RMS in dBFS across a mono stem."""
    if mono.size == 0 or sample_rate <= 0:
        return -120.0
    win = max(1, int(round(window_sec * sample_rate)))
    if len(mono) <= win:
        return _signal_rms_dbfs(mono)
    step = max(1, win // 2)
    best = -120.0
    for start in range(0, len(mono) - win + 1, step):
        lvl = _signal_rms_dbfs(mono[start : start + win])
        if lvl > best:
            best = lvl
    return best


def estimate_bass_f0_2x(
    mono: np.ndarray,
    sample_rate: int,
    *,
    hop_length: int = 256,
    trough_threshold: float = 0.15,
) -> tuple[np.ndarray, float]:
    """Estimate bass MIDI pitch contour down to B0 (30.87 Hz) via pure-NumPy 2x-speed YIN (-12 st).

    Treating ``mono`` at ``2 * sample_rate`` shifts ``B0 (30.87 Hz)`` up to ``B1 (61.74 Hz)``
    where FFT-based YIN CMNDF resolves sub-40 Hz fundamentals cleanly without Numba JIT.
    """
    hop_sec = float(hop_length) / max(float(sample_rate), 1.0)
    if mono.size < 512 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float64), hop_sec

    sr_2x = float(sample_rate) * 2.0
    fmin_2x = 440.0 * (2.0 ** ((35 - 69) / 12.0)) * 0.94  # ~58.0 Hz (2x B0)
    fmax_2x = 440.0 * (2.0 ** ((79 - 69) / 12.0))  # ~784 Hz (2x G4)

    frame_len = (
        2048 if mono.size >= 2048 else (1 << int(math.floor(math.log2(mono.size))))
    )
    half_len = frame_len // 2
    min_lag = max(2, int(math.floor(sr_2x / fmax_2x)))
    max_lag = min(half_len - 2, int(math.ceil(sr_2x / fmin_2x)))
    if max_lag <= min_lag + 2:
        return np.zeros(0, dtype=np.float64), hop_sec

    padded = np.pad(
        mono.astype(np.float64, copy=False), (0, frame_len), mode="constant"
    )
    n_frames = 1 + max(0, (len(mono) - 1) // hop_length)
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float64), hop_sec

    starts = np.arange(n_frames, dtype=np.int64) * hop_length
    idx = starts[:, np.newaxis] + np.arange(frame_len, dtype=np.int64)[np.newaxis, :]
    frames = padded[idx]

    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-18)
    n_fft = 1 << int(math.ceil(math.log2(frame_len * 2)))
    x_first = frames[:, :half_len]

    sq = frames * frames
    cs = np.concatenate(
        [np.zeros((n_frames, 1), dtype=np.float64), np.cumsum(sq, axis=1)], axis=1
    )
    lags = np.arange(max_lag + 1, dtype=np.int64)
    e1 = cs[:, half_len : half_len + 1]
    e2 = cs[:, half_len + lags] - cs[:, lags]

    fft_full = np.fft.rfft(frames, n=n_fft, axis=1)
    fft_first = np.fft.rfft(x_first, n=n_fft, axis=1)
    acf = np.fft.irfft(fft_full * np.conj(fft_first), n=n_fft, axis=1)[:, : max_lag + 1]
    diff = np.maximum(0.0, e1 + e2 - 2.0 * acf)

    cum_diff = np.cumsum(diff[:, 1:], axis=1)
    tau_arr = np.arange(1, max_lag + 1, dtype=np.float64)[np.newaxis, :]
    cmndf = np.ones_like(diff)
    cmndf[:, 1:] = np.where(
        cum_diff > 1e-12, diff[:, 1:] * tau_arr / np.maximum(cum_diff, 1e-12), 1.0
    )

    midi_contour = np.full(n_frames, np.nan, dtype=np.float64)
    for f_idx in range(n_frames):
        if frame_rms[f_idx] < 1e-4:
            continue
        row = cmndf[f_idx]
        seg = row[min_lag : max_lag + 1]
        below = np.flatnonzero(seg < trough_threshold)
        if below.size > 0:
            tau = min_lag + int(below[0])
            while tau + 1 <= max_lag and row[tau + 1] < row[tau]:
                tau += 1
        else:
            rel_min = int(np.argmin(seg))
            if float(seg[rel_min]) > 0.35:
                continue
            tau = min_lag + rel_min

        tau_refined = float(tau)
        if 1 <= tau < max_lag:
            y0, y1, y2 = float(row[tau - 1]), float(row[tau]), float(row[tau + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                if abs(delta) < 1.0:
                    tau_refined += delta

        f0_hz_2x = sr_2x / max(tau_refined, 1.0)
        if fmin_2x * 0.98 <= f0_hz_2x <= fmax_2x * 1.02:
            midi_contour[f_idx] = 69.0 + 12.0 * math.log2(f0_hz_2x / 440.0) - 12.0

    return midi_contour, hop_sec


def _bass_attack_frames(
    audio: np.ndarray, sample_rate: int, hop_sec: float
) -> list[int]:
    """Locate isolated attacks that spectral flux can place on a ringing tail."""
    hop = max(1, round(0.01 * sample_rate))
    if audio.ndim == 2 and audio.shape[0] < audio.shape[1]:
        audio = audio.T
    frames = len(audio) // hop
    if frames < 7:
        return []
    samples = audio[: frames * hop].reshape(frames, -1)
    power = np.einsum("ij,ij->i", samples, samples, dtype=np.float64) / samples.shape[1]
    db = 10 * np.log10(gaussian_filter1d(power, 1.5) + 1e-16)
    rises, _ = find_peaks(db[4:] - db[:-4], height=6, distance=9)
    floor_db = np.max(db) - 20
    onsets: list[int] = []
    for rise in rises:
        ahead = db[rise + 2 : rise + 10]
        peak_db = float(np.max(ahead))
        if peak_db < floor_db:
            continue
        onset = rise + 2 + int(np.argmax(ahead >= peak_db - 9))
        onsets.append(onset)

    occupied = np.zeros(frames, dtype=bool)
    for onset in onsets:
        occupied[max(0, onset - 9) : onset + 10] = True
    peaks, _ = find_peaks(db, height=floor_db, prominence=7, distance=12)
    previous = 0
    for peak in peaks:
        left = max(previous, peak - 16)
        valley = left + int(np.argmin(db[left:peak]))
        onset = valley + int(np.argmax(db[valley : peak + 1] >= db[peak] - 9))
        if not occupied[onset]:
            onsets.append(onset)
        previous = peak
    return [round(t * hop / sample_rate / hop_sec) for t in sorted(onsets)]


def _with_duration(note: dict[str, Any], duration: float) -> dict[str, Any]:
    result = dict(note, d=duration)
    if "dur" in result:
        result["dur"] = duration
    return result


def split_repeated_bass_reattacks(
    notes: Sequence[dict[str, Any]],
    mono: np.ndarray,
    sample_rate: int,
    *,
    bpm: float = 120.0,
    dip_db: float = 1.5,
    rise_db: float = 3.0,
    peak_floor_db: float = 12.0,
    monophonic: bool = False,
) -> list[dict[str, Any]]:
    """Recover re-attacks from smoothed low-band power between detected attacks.

    Twelve milliseconds of Gaussian smoothing suppresses the pressure oscillations
    of sustained B0 and above. Only the most recent pitch can claim an attack.
    The monophonic option also truncates existing sustains at the next onset.
    """
    if not notes or mono.size < 256 or sample_rate <= 0:
        return [dict(n) for n in notes]

    ordered = sorted(notes, key=_note_time)
    if monophonic:
        bounded = []
        for note, next_note in zip(ordered, ordered[1:]):
            duration = min(_note_dur(note), _note_time(next_note) - _note_time(note))
            if duration > 0:
                bounded.append(_with_duration(note, duration))
        ordered = [*bounded, ordered[-1]]

    cutoff = min(400.0, 0.45 * float(sample_rate))
    sos = butter(4, cutoff, btype="low", fs=float(sample_rate), output="sos")
    low = sosfilt(sos, mono.astype(np.float64))

    hop = 64
    hop_sec = hop / sample_rate
    power = np.mean(low[: low.size // hop * hop].reshape(-1, hop) ** 2, axis=1)
    envelope = gaussian_filter1d(power, sigma=0.012 / hop_sec)
    env_db = 10.0 * np.log10(envelope + 1e-16)
    min_gap = max(0.12, 0.75 * 60.0 / max(40.0, bpm) / 4.0)
    out: list[dict[str, Any]] = []
    for index, raw in enumerate(ordered):
        t0 = _note_time(raw)
        end = t0 + _note_dur(raw)
        following = (
            _note_time(ordered[index + 1]) if index + 1 < len(ordered) else math.inf
        )
        limit = min(end, following)
        if limit - t0 < min_gap + 0.05:
            out.append(dict(raw))
            continue
        start_frame = max(0, round(t0 / hop_sec))
        segment = env_db[start_frame : round(limit / hop_sec)]
        if segment.size < 3:
            out.append(dict(raw))
            continue
        attacks = [t0]
        floor_db = float(np.max(segment)) - peak_floor_db
        valleys, props = find_peaks(-segment, prominence=min(dip_db, rise_db))
        for valley, right in zip(valleys, props["right_bases"]):
            last = max(0, round(attacks[-1] / hop_sec) - start_frame)
            if (
                valley <= last
                or np.max(segment[last:valley]) - segment[valley] < dip_db
            ):
                continue
            ahead = segment[valley : right + 1]
            peak = float(np.max(ahead))
            if peak < max(floor_db, segment[valley] + rise_db):
                continue
            crossing = int(
                np.argmax(ahead >= max(segment[valley] + rise_db, peak - 9.0))
            )
            time = round((start_frame + valley + crossing + 0.5) * hop_sec, 4)
            if (
                time - attacks[-1] >= min_gap
                and following - time >= min_gap
                and end - time >= 0.055
            ):
                attacks.append(time)
        if len(attacks) == 1:
            out.append(dict(raw))
            continue
        boundaries = [*attacks, end]
        for k in range(len(boundaries) - 1):
            sub_t = boundaries[k]
            sub_d = round(max(0.05, boundaries[k + 1] - sub_t - 0.005), 4)
            sub_note = _with_duration(raw, sub_d)
            sub_note["t"] = round(sub_t, 4)
            out.append(sub_note)

    out.sort(key=lambda x: (_note_time(x), _note_string(x), _note_fret(x)))
    return out


def select_bass_tuning(
    notes: Sequence[dict[str, Any]],
) -> tuple[str, tuple[int, ...], list[int]]:
    """Auto-select 4-string bass tuning (E Standard down to B Standard) from note pitches."""
    pitches = [int(n["midi"]) for n in notes if n.get("midi") is not None]
    if not pitches:
        return (
            "E Standard",
            BASS_STANDARD_OPEN_MIDI_6STR,
            list(BASS_STANDARD_TUNING_OFFSETS_6STR),
        )

    counts: dict[int, int] = {}
    for p in pitches:
        counts[p] = counts.get(p, 0) + 1

    min_persist_cnt = max(4, int(math.ceil(0.01 * len(pitches))))
    persistent = [p for p, c in counts.items() if c >= min_persist_cnt]
    min_persistent = min(persistent) if persistent else 28

    eligible = [cand for cand in BASS_TUNING_CANDIDATES if cand[1][0] <= min_persistent]
    if not eligible:
        eligible = [BASS_TUNING_CANDIDATES[-1]]

    best_name = "E Standard"
    best_open4: tuple[int, int, int, int] = (28, 33, 38, 43)
    best_score = float("inf")

    for name, open4, prior in eligible:
        total_cost = 0.0
        prev_fret: int | None = None
        for p in pitches:
            if p < min_persistent:
                continue
            best_note_cost = 25.0
            best_f = 0
            for s_idx, o_midi in enumerate(open4):
                f = p - o_midi
                if 0 <= f <= 20:
                    cost = -0.8 if f == 0 else (0.18 * float(f) + 0.08 * float(s_idx))
                    if prev_fret is not None and f > 0:
                        cost += 0.12 * abs(f - prev_fret)
                    if cost < best_note_cost:
                        best_note_cost = cost
                        best_f = f
            total_cost += best_note_cost
            if best_f > 0:
                prev_fret = best_f
        score = (total_cost / float(len(pitches))) + prior
        if score < best_score:
            best_score = score
            best_name = name
            best_open4 = open4

    open6: tuple[int, ...] = (
        best_open4[0],
        best_open4[1],
        best_open4[2],
        best_open4[3],
        best_open4[3] + 4,
        best_open4[3] + 9,
    )
    offsets6 = [int(open6[i]) - int(STANDARD_OPEN_MIDI[i]) for i in range(6)]
    return best_name, open6, offsets6


def detect_bass_pick_style(
    mono: np.ndarray,
    sample_rate: int,
    notes: Sequence[dict[str, Any]],
    *,
    threshold_db: float = 7.0,
) -> tuple[bool, float]:
    """Classify pick vs. fingered bass via 2-8 kHz 0-45 ms attack vs. 80-200 ms sustain."""
    if mono.size < 256 or sample_rate <= 4400 or not notes:
        return False, 0.0
    hi_hz = min(8000.0, 0.45 * float(sample_rate))
    lo_hz = min(2000.0, hi_hz * 0.5)
    sos = butter(4, [lo_hz, hi_hz], btype="band", fs=float(sample_rate), output="sos")
    hf = sosfilt(sos, mono.astype(np.float64))

    ratios: list[float] = []
    for n in notes:
        dur = _note_dur(n)
        if dur < 0.14:
            continue
        t0 = _note_time(n)
        a0 = max(0, int(round(t0 * sample_rate)))
        a1 = min(len(hf), int(round((t0 + 0.045) * sample_rate)))
        s0 = min(len(hf), int(round((t0 + 0.080) * sample_rate)))
        s1 = min(len(hf), int(round((t0 + min(0.200, dur)) * sample_rate)))
        if a1 - a0 < 16 or s1 - s0 < 16:
            continue
        atk_rms = float(np.sqrt(np.mean(hf[a0:a1] ** 2) + 1e-16))
        sus_rms = float(np.sqrt(np.mean(hf[s0:s1] ** 2) + 1e-16))
        note_rms = float(np.sqrt(np.mean(mono[a0:s1].astype(np.float64) ** 2) + 1e-16))
        if atk_rms < note_rms * 0.02:
            ratios.append(0.0)
            continue
        hf_floor = max(sus_rms, note_rms * 0.005)
        atk_db = 20.0 * math.log10(atk_rms + 1e-12)
        sus_db = 20.0 * math.log10(hf_floor + 1e-12)
        ratios.append(atk_db - sus_db)

    if not ratios:
        return False, 0.0
    pick_index_db = round(float(np.median(ratios)), 2)
    return bool(pick_index_db >= threshold_db), pick_index_db


def build_alt_bass_notes(
    bass_notes: Sequence[dict[str, Any]],
    beats: Sequence[dict[str, Any]] | None = None,
    *,
    mode: str = "off",
) -> list[dict[str, Any]]:
    """Build an optional simplified warm-up root-skeleton Alt. Bass arrangement."""
    norm_mode = str(mode or "off").strip().lower()
    if norm_mode == "off" or not bass_notes:
        return []
    if norm_mode not in VALID_ALT_BASS_MODES:
        raise ValueError(f"Unsupported alt_bass mode: {mode}")

    ordered = sorted((dict(n) for n in bass_notes), key=_note_time)
    if beats:
        beat_times = sorted(
            float(b["time"]) for b in beats if isinstance(b, dict) and "time" in b
        )
        med_ibi = (
            float(np.median(np.diff(np.asarray(beat_times, dtype=np.float64))))
            if len(beat_times) >= 2
            else 0.5
        )
    else:
        med_ibi = 0.5

    slot_sec = {
        "bar": med_ibi * 4.0,
        "half": med_ibi * 2.0,
        "beat": med_ibi,
        "eighth": med_ibi * 0.5,
    }[norm_mode]

    kept: list[dict[str, Any]] = []
    last_slot = -1
    for n in ordered:
        slot = int(math.floor(_note_time(n) / max(slot_sec, 0.05)))
        if slot != last_slot:
            kept.append(dict(n))
            last_slot = slot

    for idx in range(len(kept) - 1):
        gap = _note_time(kept[idx + 1]) - _note_time(kept[idx])
        kept[idx]["d"] = round(max(_note_dur(kept[idx]), max(0.08, gap - 0.02)), 4)
    return sanitize_same_string_intervals(kept)


def transcribe_bass_stem(
    bass_audio: np.ndarray,
    sample_rate: int,
    *,
    duration: float | None = None,
    mix_audio: np.ndarray | None = None,
    bpm: float = 120.0,
    beats: Sequence[dict[str, Any]] | None = None,
    min_stem_rms_dbfs: float = -65.0,
    min_note_rms_dbfs: float = -60.0,
    relative_lufs_gate_db: float = -16.0,
    min_bass_lufs: float = -45.0,
    alt_bass_mode: str = "off",
    monophonic: bool = False,
) -> tuple[list[dict[str, Any]], list[int], dict[str, Any]]:
    """Transcribe a 4-string bass arrangement down to B0 with LUFS gate, 2x F0, and re-attack splitting."""
    empty_meta: dict[str, Any] = {
        "tuning_name": "E Standard",
        "open_midi": list(BASS_STANDARD_OPEN_MIDI_6STR),
        "bass_picked": False,
        "pick_index_db": 0.0,
        "bass_lufs": float("-inf"),
        "mix_lufs": float("-inf"),
        "relative_lufs_db": None,
        "skipped_reason": None,
        "reattack_splits_added": 0,
        "alt_bass_notes": [],
    }
    if bass_audio.size == 0 or sample_rate <= 0:
        empty_meta["skipped_reason"] = "empty_audio"
        return [], list(BASS_STANDARD_TUNING_OFFSETS_6STR), empty_meta

    mono = phase_safe_stereo_to_mono(bass_audio)
    bass_lufs = compute_integrated_lufs(bass_audio, sample_rate)
    empty_meta["bass_lufs"] = round(bass_lufs, 2) if math.isfinite(bass_lufs) else None

    if mix_audio is not None and mix_audio.size > 0:
        mix_lufs = compute_integrated_lufs(mix_audio, sample_rate)
        empty_meta["mix_lufs"] = round(mix_lufs, 2) if math.isfinite(mix_lufs) else None
        if not math.isfinite(bass_lufs):
            empty_meta["skipped_reason"] = "silent_bass_lufs"
            return [], list(BASS_STANDARD_TUNING_OFFSETS_6STR), empty_meta
        if math.isfinite(mix_lufs):
            rel_db = bass_lufs - mix_lufs
            empty_meta["relative_lufs_db"] = round(rel_db, 2)
            if rel_db < relative_lufs_gate_db:
                empty_meta["skipped_reason"] = "relative_lufs_below_gate"
                return [], list(BASS_STANDARD_TUNING_OFFSETS_6STR), empty_meta
        if bass_lufs < min_bass_lufs:
            empty_meta["skipped_reason"] = "bass_lufs_below_floor"
            return [], list(BASS_STANDARD_TUNING_OFFSETS_6STR), empty_meta
    elif _max_window_rms_dbfs(mono, sample_rate, window_sec=1.0) < min_stem_rms_dbfs:
        empty_meta["skipped_reason"] = "rms_below_floor"
        return [], list(BASS_STANDARD_TUNING_OFFSETS_6STR), empty_meta

    fmin_midi = 23  # B0 (30.87 Hz)
    n_cqt_bins = 42  # B0 (23) .. E4 (64)
    hop_length = 256
    db, flux, hop_sec = compute_stereo_cqt_and_flux(
        bass_audio,
        sample_rate,
        fmin_midi=fmin_midi,
        n_bins=n_cqt_bins,
        hop_length=hop_length,
    )
    if db.shape[1] < 4:
        empty_meta["skipped_reason"] = "too_short"
        return [], list(BASS_STANDARD_TUNING_OFFSETS_6STR), empty_meta

    f0_midi_contour, f0_hop_sec = estimate_bass_f0_2x(
        mono, sample_rate, hop_length=hop_length
    )

    max_dur = (
        float(duration)
        if duration is not None and duration > 0
        else float(len(mono)) / float(sample_rate)
    )
    flux_med = float(np.median(flux)) + 0.12
    flux_thresh = max(flux_med * 1.45, float(np.percentile(flux, 68)))

    n_frames = min(db.shape[1], len(flux))
    last_onset_frame = -10
    min_gap_frames = max(3, int(round(0.085 / hop_sec)))
    max_bt_frames = max(1, int(round(0.060 / hop_sec)))

    peak_candidates: list[tuple[int, int]] = []
    for f_idx in range(1, n_frames - 2):
        if f_idx - last_onset_frame < min_gap_frames:
            continue
        if (
            flux[f_idx] >= flux_thresh
            and flux[f_idx] >= flux[f_idx - 1]
            and flux[f_idx] >= flux[f_idx + 1]
        ):
            bt = f_idx
            while bt > max(0, f_idx - max_bt_frames) and flux[bt - 1] < flux[bt]:
                bt -= 1
            peak_candidates.append((f_idx, bt))
            last_onset_frame = f_idx

    energy_frames = _bass_attack_frames(bass_audio, sample_rate, hop_sec)
    if not peak_candidates and not energy_frames:
        empty_meta["skipped_reason"] = "no_onsets"
        return [], list(BASS_STANDARD_TUNING_OFFSETS_6STR), empty_meta

    # Attack-peak minus song-median backtrack prevents ringing tails from pulling onsets early.
    bt_deltas = [float(pk - bt) * hop_sec for pk, bt in peak_candidates]
    median_bt_sec = float(np.median(bt_deltas)) if bt_deltas else 0.0
    backtrack = round(median_bt_sec / hop_sec)
    occupied = np.zeros(n_frames, dtype=bool)
    candidates = []
    for frame in energy_frames:
        if frame < n_frames and not occupied[frame]:
            candidates.append((frame, frame))
            occupied[max(0, frame - min_gap_frames + 1) : frame + min_gap_frames] = True
    for frame, _ in peak_candidates:
        onset_frame = max(0, frame - backtrack)
        if not occupied[onset_frame]:
            candidates.append((onset_frame, frame))

    prelim_notes: list[dict[str, Any]] = []
    pc_hist = np.zeros(12, dtype=np.float64)

    for onset_frame, f_idx in sorted(candidates):
        win_end = min(db.shape[1], f_idx + max(3, int(round(0.08 / hop_sec))))
        col_profile = np.median(db[:36, f_idx:win_end], axis=1)
        best_bin = int(np.argmax(col_profile))
        peak_db = float(col_profile[best_bin])
        if peak_db < -28.0:
            continue
        if best_bin >= 12 and float(col_profile[best_bin - 12]) >= peak_db - 6.0:
            best_bin -= 12
            peak_db = float(col_profile[best_bin])
        cqt_midi = fmin_midi + best_bin

        t_onset = round(onset_frame * hop_sec, 4)
        if t_onset >= max_dur - 0.08:
            break
        s0 = max(0, int(round(t_onset * sample_rate)))
        s1 = min(len(mono), s0 + max(1, int(round(0.12 * sample_rate))))
        if _signal_rms_dbfs(mono[s0:s1]) < min_note_rms_dbfs:
            continue

        f_end = f_idx + 2
        max_f_end = min(db.shape[1], f_idx + int(round(2.5 / hop_sec)))
        while f_end < max_f_end and float(db[best_bin, f_end]) >= peak_db - 12.0:
            f_end += 1
        dur_sec = round(
            min(max(0.08, float(f_end - f_idx) * hop_sec), max_dur - t_onset - 0.01),
            4,
        )

        # 2x-speed F0 estimate over the note body
        f0_start = max(0, int(round((t_onset + 0.015) / f0_hop_sec)))
        f0_stop = min(
            len(f0_midi_contour),
            max(f0_start + 1, int(round((t_onset + min(dur_sec, 0.25)) / f0_hop_sec))),
        )
        f0_slice = f0_midi_contour[f0_start:f0_stop]
        valid_f0 = f0_slice[np.isfinite(f0_slice)]
        f0_midi: int | None = None
        if valid_f0.size > 0:
            cand_f0 = int(round(float(np.median(valid_f0))))
            if 23 <= cand_f0 <= 64:
                f0_midi = cand_f0

        chosen_midi = cqt_midi
        if f0_midi is not None:
            diff = abs(f0_midi - cqt_midi)
            if diff == 0:
                chosen_midi = f0_midi
                pc_hist[chosen_midi % 12] += dur_sec
            elif diff == 12 and f0_midi < cqt_midi:
                # 2x F0 caught true low fundamental (e.g. B0/C1/D1) when CQT locked on 2nd harmonic
                chosen_midi = f0_midi
                pc_hist[chosen_midi % 12] += dur_sec
            elif diff <= 2:
                chosen_midi = (
                    f0_midi  # Resolved below via empirical modal scale tie-breaker
                )
        else:
            pc_hist[cqt_midi % 12] += dur_sec

        prelim_notes.append(
            {
                "t": t_onset,
                "d": dur_sec,
                "midi": chosen_midi,
                "_cqt_midi": cqt_midi,
                "_f0_midi": f0_midi,
            }
        )

    if not prelim_notes:
        empty_meta["skipped_reason"] = "no_valid_notes"
        return [], list(BASS_STANDARD_TUNING_OFFSETS_6STR), empty_meta

    # Empirical modal scale tie-breaker for 1-2 semitone CQT vs. 2x-F0 disagreements.
    if float(np.sum(pc_hist)) > 0.0:
        for n in prelim_notes:
            cqt_m = int(n["_cqt_midi"])
            f0_m = n["_f0_midi"]
            if f0_m is not None and 1 <= abs(int(f0_m) - cqt_m) <= 2:
                n["midi"] = (
                    int(f0_m)
                    if pc_hist[int(f0_m) % 12] >= pc_hist[cqt_m % 12]
                    else cqt_m
                )

    for n in prelim_notes:
        n.pop("_cqt_midi", None)
        n.pop("_f0_midi", None)

    # Low-band (<400 Hz) repeated-note re-attack splitting
    before_split = len(prelim_notes)
    split_notes = split_repeated_bass_reattacks(
        prelim_notes, mono, sample_rate, bpm=bpm, monophonic=monophonic
    )
    splits_added = max(0, len(split_notes) - before_split)

    if max_dur >= 30.0:
        span_sec = float(split_notes[-1]["t"]) - float(split_notes[0]["t"])
        if len(split_notes) < 8 or span_sec < 5.0:
            empty_meta["skipped_reason"] = "sparse_long_track"
            return [], list(BASS_STANDARD_TUNING_OFFSETS_6STR), empty_meta

    tuning_name, open_midi_6, tuning_offsets_6 = select_bass_tuning(split_notes)

    for n in split_notes:
        p = int(n["midi"])
        s_guess = 0
        f_guess = max(0, p - int(open_midi_6[0]))
        for s_cand in range(4):
            f_cand = p - int(open_midi_6[s_cand])
            if 0 <= f_cand <= 20:
                s_guess, f_guess = s_cand, f_cand
                break
        n["string"] = s_guess
        n["fret"] = f_guess

    decoded = viterbi_decode_fretboard(
        split_notes,
        open_midi=open_midi_6,
        max_fret=20,
        preferred_fret_center=3.5,
        audiofret_prior_weight=0.0,
    )

    clamped: list[dict[str, Any]] = []
    for n in decoded:
        p = _note_midi_safe(n, open_midi_6)
        s = _note_string(n)
        f = _note_fret(n)
        if s > 3:
            for cand_s in (3, 2, 1, 0):
                cand_f = p - int(open_midi_6[cand_s])
                if 0 <= cand_f <= 22:
                    s, f = cand_s, cand_f
                    break
        clamped.append(
            {
                "t": _note_time(n),
                "d": _note_dur(n),
                "string": s,
                "fret": f,
                "midi": int(open_midi_6[s]) + f,
            }
        )

    sanitized = sanitize_same_string_intervals(clamped)
    bass_picked, pick_index_db = detect_bass_pick_style(mono, sample_rate, sanitized)
    alt_notes = build_alt_bass_notes(sanitized, beats=beats, mode=alt_bass_mode)

    meta: dict[str, Any] = {
        **empty_meta,
        "tuning_name": tuning_name,
        "open_midi": list(open_midi_6),
        "bass_picked": bass_picked,
        "pick_index_db": pick_index_db,
        "reattack_splits_added": splits_added,
        "energy_attack_candidates": len(energy_frames),
        "pre_split_notes": before_split,
        "alt_bass_mode": alt_bass_mode,
        "alt_bass_notes": alt_notes,
    }
    return sanitized, tuning_offsets_6, meta
