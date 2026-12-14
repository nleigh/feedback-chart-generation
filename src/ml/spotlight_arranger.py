"""Multi-instrument phrase-level spotlight arranger and E-standard tuning lock.

Dynamically follows the most playable, musically interesting foreground voice
across 6 separated stems (guitar, piano, sax/other, vocals, bass, rhythm chords)
using global phrase-level Viterbi lookahead with switching hysteresis, while
keeping every note playable in a single guitar tuning (e.g. E Standard).
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.ndimage import median_filter
import soundfile as sf

from src.formatting.chord_shapes import OPEN_FINGERINGS, chord_fingers
from src.ml.guitar_acoustics import COMMON_GUITAR_TUNINGS, phase_safe_stereo_to_mono
from src.ml.loop_arrangement_refinement import (
    _compact_keyboard_grip,
    _keyboard_harmony,
    _window_pitch_evidence,
)
from src.ml.spotlight_musicality import (  # noqa: F401
    annotate_spotlight_articulations as annotate_spotlight_articulations,
    detect_cross_stem_neo_soul_chords as detect_cross_stem_neo_soul_chords,
    inject_pocket_fills as inject_pocket_fills,
)
from src.ml.tab_note_utils import STANDARD_OPEN_MIDI

SPOTLIGHT_ROLES: tuple[str, ...] = (
    "guitar_lead",
    "piano_lead",
    "sax_lead",
    "vocal_lead",
    "bass_groove",
    "rhythm_chord",
)

_TUNING_ALIASES: dict[str, str] = {
    "e": "E Standard",
    "e_standard": "E Standard",
    "standard": "E Standard",
    "e standard": "E Standard",
    "drop_d": "Drop D",
    "drop d": "Drop D",
    "eb": "Eb Standard",
    "eb_standard": "Eb Standard",
    "eb standard": "Eb Standard",
    "drop_cs": "Drop C#",
    "drop_c#": "Drop C#",
    "drop c#": "Drop C#",
    "d": "D Standard",
    "d_standard": "D Standard",
    "d standard": "D Standard",
    "drop_c": "Drop C",
    "drop c": "Drop C",
}


def resolve_forced_tuning(force_tuning: str | None) -> dict[str, Any] | None:
    """Resolve a user-requested tuning name into open MIDI pitches and offsets."""
    if force_tuning is None:
        return None
    key = str(force_tuning).strip().lower()
    if not key or key in ("auto", "none"):
        return None
    canonical = _TUNING_ALIASES.get(key)
    if canonical is None:
        valid = ", ".join(sorted(COMMON_GUITAR_TUNINGS))
        raise ValueError(
            f"Unsupported force_tuning '{force_tuning}'. Expected one of: {valid}"
        )
    open_midi = list(COMMON_GUITAR_TUNINGS[canonical])
    offsets = [int(p) - int(std) for p, std in zip(open_midi, STANDARD_OPEN_MIDI)]
    return {
        "tuning_name": canonical,
        "open_midi": open_midi,
        "tuning_offsets": offsets,
        "capo": 0,
        "forced": True,
    }


def fold_midi_to_guitar_range(
    midi: int,
    open_midi: Sequence[int] = STANDARD_OPEN_MIDI,
    *,
    max_fret: int = 19,
) -> int:
    """Fold a single MIDI pitch by octaves into playable guitar range."""
    low = int(min(open_midi))
    high = int(max(open_midi)) + int(max_fret)
    p = int(midi)
    while p < low:
        p += 12
    while p > high:
        p -= 12
    return p


def fold_phrase_pitches_to_guitar(
    notes: list[dict[str, Any]],
    open_midi: Sequence[int] = STANDARD_OPEN_MIDI,
    *,
    target_center_midi: float = 62.0,
    max_fret: int = 19,
) -> list[dict[str, Any]]:
    """Octave-fold a phrase coherently into comfortable guitar range."""
    if not notes:
        return []
    low = int(min(open_midi))
    high = int(max(open_midi)) + int(max_fret)
    pitches = [int(n["midi"]) for n in notes]
    med = float(np.median(pitches))

    best_shift = 0
    best_score = math.inf
    for shift in (-24, -12, 0, 12, 24):
        shifted = [p + shift for p in pitches]
        oob = sum(1 for p in shifted if p < low or p > high)
        center_dist = abs((med + shift) - float(target_center_midi))
        score = oob * 25.0 + center_dist
        if score < best_score:
            best_score = score
            best_shift = shift

    folded: list[dict[str, Any]] = []
    for n in notes:
        item = dict(n)
        src_p = int(item["midi"])
        item.setdefault("source_midi", src_p)
        p = fold_midi_to_guitar_range(src_p + best_shift, open_midi, max_fret=max_fret)
        item["midi"] = p
        folded.append(item)

    # Tame isolated 1-note 2nd-harmonic octave spikes (+11..+24 st above both neighbors)
    for idx in range(1, len(folded) - 1):
        cur = folded[idx]
        dur = float(cur.get("d", cur.get("dur", 0.2)))
        if dur > 0.32:
            continue
        p_prev = int(folded[idx - 1]["midi"])
        p_cur = int(cur["midi"])
        p_next = int(folded[idx + 1]["midi"])
        if p_cur - p_prev >= 11 and p_cur - p_next >= 11 and p_cur - 12 >= low:
            cur["midi"] = p_cur - 12
    return folded


def lock_phrase_hand_box(
    notes: list[dict[str, Any]],
    open_midi: Sequence[int] = STANDARD_OPEN_MIDI,
    *,
    window_sec: float = 3.0,
    jump_threshold: int = 5,
    max_fret: int = 18,
) -> tuple[list[dict[str, Any]], int]:
    """Snap outlier single-note fret jumps back into the local mid-neck hand box."""
    if not notes or len(open_midi) < 6:
        return [dict(n) for n in notes], 0

    ordered = sorted((dict(n) for n in notes), key=lambda n: float(n["t"]))
    clusters: list[list[int]] = []
    for idx, n in enumerate(ordered):
        if not clusters or float(n["t"]) - float(ordered[clusters[-1][0]]["t"]) > 0.025:
            clusters.append([idx])
        else:
            clusters[-1].append(idx)

    reboxed = 0
    for c_idx, cl in enumerate(clusters):
        if len(cl) != 1:
            continue
        i = cl[0]
        n = ordered[i]
        if (
            n.get("techniques")
            or n.get("bend_points")
            or n.get("bnv")
            or n.get("slide_to_fret") is not None
        ):
            continue
        t_cur = float(n["t"])
        f_cur = int(n["fret"])
        s_cur = int(n["string"])
        if f_cur == 0:
            continue
        midi = int(n.get("midi", int(open_midi[s_cur]) + f_cur))

        near_frets = [
            int(ordered[j]["fret"])
            for j in range(max(0, i - 10), min(len(ordered), i + 11))
            if j != i
            and abs(float(ordered[j]["t"]) - t_cur) <= window_sec
            and 0 < int(ordered[j]["fret"]) <= 12
        ]
        target_box = float(np.median(near_frets)) if near_frets else 6.5
        target_box = max(4.5, min(9.5, target_box))

        prev_f = (
            int(ordered[clusters[c_idx - 1][0]]["fret"])
            if c_idx > 0
            else int(round(target_box))
        )
        prev_dt = (
            t_cur - float(ordered[clusters[c_idx - 1][0]]["t"]) if c_idx > 0 else 9.9
        )
        fast_jump = prev_dt <= 0.40 and prev_f > 0 and abs(f_cur - prev_f) >= 6

        if abs(float(f_cur) - target_box) < jump_threshold and not fast_jump:
            continue

        best: tuple[float, int, int] | None = None
        for cand_s in range(len(open_midi)):
            cand_f = midi - int(open_midi[cand_s])
            if cand_f < 1 or cand_f > max_fret:
                continue
            if cand_s in (0, 1) and cand_f >= 11:
                continue
            jump_prev = abs(cand_f - prev_f) if (prev_dt <= 0.50 and prev_f > 0) else 0
            cost = abs(float(cand_f) - target_box) + 0.55 * jump_prev
            if best is None or cost < best[0]:
                best = (cost, cand_s, cand_f)

        curr_jump_prev = abs(f_cur - prev_f) if (prev_dt <= 0.50 and prev_f > 0) else 0
        curr_cost = abs(float(f_cur) - target_box) + 0.55 * curr_jump_prev
        if (
            best is not None
            and best[0] + 1.2 < curr_cost
            and (best[1], best[2]) != (s_cur, f_cur)
        ):
            n["string"] = best[1]
            n["fret"] = best[2]
            n["midi"] = midi
            reboxed += 1
    return ordered, reboxed


def demud_high_wound_notes(
    notes: list[dict[str, Any]],
    open_midi: Sequence[int] = STANDARD_OPEN_MIDI,
    *,
    min_muddy_fret: int = 11,
    max_target_fret: int = 13,
) -> tuple[list[dict[str, Any]], int]:
    """Re-voice muddy high-fret wound-string notes (E/A f11+) onto cleaner mid strings."""
    if not notes or len(open_midi) < 6:
        return [dict(n) for n in notes], 0

    ordered = sorted((dict(n) for n in notes), key=lambda n: float(n["t"]))
    # Group simultaneous attacks so we never collide strings within a chord.
    clusters: list[list[int]] = []
    for idx, n in enumerate(ordered):
        if not clusters or float(n["t"]) - float(ordered[clusters[-1][0]]["t"]) > 0.025:
            clusters.append([idx])
        else:
            clusters[-1].append(idx)

    moved = 0
    for cl in clusters:
        # First try shifting an entire simultaneous multi-note shape up +1 or +2 strings
        if len(cl) >= 2 and any(
            int(ordered[i]["string"]) in (0, 1)
            and int(ordered[i]["fret"]) >= min_muddy_fret
            for i in cl
        ):
            for s_shift in (1, 2):
                proposed: list[tuple[int, int, int]] = []
                ok = True
                for i in cl:
                    ni = ordered[i]
                    si = int(ni["string"])
                    fi = int(ni["fret"])
                    mi = int(ni.get("midi", int(open_midi[si]) + fi))
                    ns = si + s_shift
                    if ns >= len(open_midi):
                        ok = False
                        break
                    nf = mi - int(open_midi[ns])
                    if (
                        nf < 1
                        or nf > max_target_fret
                        or (ns in (0, 1) and nf >= min_muddy_fret)
                    ):
                        ok = False
                        break
                    proposed.append((ns, nf, mi))
                if ok and len({p[0] for p in proposed}) == len(proposed):
                    pos_f = [p[1] for p in proposed if p[1] > 0]
                    if len(pos_f) <= 1 or (max(pos_f) - min(pos_f)) <= 3:
                        for idx_in_cl, (ns, nf, mi) in zip(cl, proposed):
                            if (
                                int(ordered[idx_in_cl]["string"]),
                                int(ordered[idx_in_cl]["fret"]),
                            ) != (ns, nf):
                                moved += 1
                            ordered[idx_in_cl]["string"] = ns
                            ordered[idx_in_cl]["fret"] = nf
                            ordered[idx_in_cl]["midi"] = mi
                        break

        used_strings = {int(ordered[i]["string"]) for i in cl}
        for i in cl:
            n = ordered[i]
            s = int(n["string"])
            f = int(n["fret"])
            if s not in (0, 1) or f < min_muddy_fret:
                continue
            midi = int(n.get("midi", int(open_midi[s]) + f))
            # Find cleaner alternatives on A2 (frets 2..9) or D/G/B (frets 1..max_target_fret)
            candidates: list[tuple[float, int, int]] = []
            for cand_s in (1, 2, 3, 4):
                if cand_s in used_strings or cand_s <= s:
                    continue
                cand_f = midi - int(open_midi[cand_s])
                max_f = 9 if cand_s == 1 else max_target_fret
                if 1 <= cand_f <= max_f:
                    # Prefer frets 5..8 in the comfortable mid-neck box
                    score = abs(cand_f - 6.5) + (
                        0.6 if cand_s == 1 else 0.25 * (cand_s - 2)
                    )
                    candidates.append((score, cand_s, cand_f))
            if not candidates:
                continue
            candidates.sort()
            _, new_s, new_f = candidates[0]
            used_strings.discard(s)
            used_strings.add(new_s)
            n["string"] = new_s
            n["fret"] = new_f
            n["midi"] = midi
            moved += 1
    return ordered, moved


def build_spotlight_phrases(
    duration: float,
    beats: Sequence[dict[str, Any]] | None = None,
    *,
    bars_per_phrase: int = 2,
    fallback_sec: float = 4.0,
) -> list[tuple[float, float]]:
    """Partition the track into beat-aligned musical phrases for lookahead selection."""
    if duration <= 0.0:
        return []
    downbeats = [
        float(b["time"])
        for b in (beats or [])
        if int(b.get("measure", -1)) > 0
        and 0.0 <= float(b.get("time", -1.0)) < duration
    ]
    if len(downbeats) >= 3:
        cuts = [0.0]
        for idx in range(0, len(downbeats), max(1, bars_per_phrase)):
            t = downbeats[idx]
            if t - cuts[-1] >= 1.8:
                cuts.append(t)
        if duration - cuts[-1] < 1.5 and len(cuts) >= 2:
            cuts[-1] = duration
        else:
            cuts.append(duration)
        return [
            (round(a, 4), round(b, 4)) for a, b in zip(cuts, cuts[1:]) if b - a > 0.2
        ]

    n_chunks = max(1, int(round(duration / max(1.5, fallback_sec))))
    step = duration / float(n_chunks)
    return [
        (round(i * step, 4), round(min(duration, (i + 1) * step), 4))
        for i in range(n_chunks)
    ]


def _stem_rms_db(audio: np.ndarray, sr: int, start: float, end: float) -> float:
    i0 = max(0, int(round(start * sr)))
    i1 = min(len(audio), int(round(end * sr)))
    if i1 <= i0:
        return -100.0
    seg = audio[i0:i1]
    rms = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64)) + 1e-12))
    return 20.0 * math.log10(rms + 1e-12)


def extract_monophonic_stem_notes(
    audio_mono: np.ndarray,
    sr: int,
    *,
    fmin_hz: float,
    fmax_hz: float,
    layer: str,
    min_voiced_prob: float = 0.45,
    min_rms_db: float = -40.0,
    min_dur_sec: float = 0.09,
    max_dur_sec: float = 3.5,
    hop_length: int = 512,
    frame_length: int = 2048,
) -> list[dict[str, Any]]:
    """Extract clean monophonic melody/bass notes via pure-NumPy/SciPy harmonic f0."""
    from scipy.signal import stft

    if len(audio_mono) < frame_length:
        return []
    target_sr = 16000
    if sr != target_sr:
        y = librosa.resample(
            audio_mono.astype(np.float32), orig_sr=sr, target_sr=target_sr
        )
    else:
        y = audio_mono.astype(np.float32, copy=False)

    nfft = max(4096, frame_length * 2)
    freqs, times, zxx = stft(
        y,
        fs=target_sr,
        window="hann",
        nperseg=frame_length,
        noverlap=frame_length - hop_length,
        nfft=nfft,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(zxx)
    n_bins, n_frames = mag.shape
    if n_frames < 2:
        return []

    hop_sec = (
        float(times[1] - times[0])
        if n_frames > 1
        else float(hop_length) / float(target_sr)
    )
    # Time-domain RMS aligned to STFT frames (never bin-count-dependent)
    frame_rms = librosa.feature.rms(
        y=y, frame_length=frame_length, hop_length=hop_length, center=True
    )[0]
    n_frames = min(n_frames, len(frame_rms))
    mag = mag[:, :n_frames]
    times = times[:n_frames]
    rms_db = 20.0 * np.log10(np.maximum(frame_rms[:n_frames], 1e-9))

    # Build Harmonic Product / Sum Spectrum over [fmin_hz, fmax_hz]
    lo_bin = max(1, int(math.floor(fmin_hz * nfft / float(target_sr))))
    hi_bin = min(n_bins - 2, int(math.ceil(fmax_hz * nfft / float(target_sr))))
    if hi_bin <= lo_bin:
        return []

    band_bins = np.arange(lo_bin, hi_bin + 1)
    # Sum fundamental + 2nd + 3rd harmonic magnitudes (weighted) for robust f0
    h_score = mag[band_bins, :].copy()
    for h_idx, weight in ((2, 0.55), (3, 0.30)):
        h_bins = band_bins * h_idx
        in_range = h_bins < n_bins
        if np.any(in_range):
            h_score[in_range, :] += weight * mag[h_bins[in_range], :]

    best_rel = np.argmax(h_score, axis=0)
    best_bins = band_bins[best_rel]
    peak_vals = h_score[best_rel, np.arange(n_frames)]
    med_vals = np.median(h_score, axis=0) + 1e-9
    # Tonality / voiced confidence in [0, 1] from peak-to-median spectral ratio
    snr_ratio = peak_vals / med_vals
    voiced_prob = np.clip((snr_ratio - 3.0) / 14.0, 0.0, 1.0)

    # Sub-bin parabolic frequency refinement on fundamental bin
    f0 = np.zeros(n_frames, dtype=np.float64)
    for t_i in range(n_frames):
        b = int(best_bins[t_i])
        if 1 <= b < n_bins - 1:
            y_l, y_c, y_r = (
                float(mag[b - 1, t_i]),
                float(mag[b, t_i]),
                float(mag[b + 1, t_i]),
            )
            denom = y_l - 2.0 * y_c + y_r
            delta = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-12 else 0.0
            delta = max(-0.5, min(0.5, delta))
            f0[t_i] = (b + delta) * float(target_sr) / float(nfft)
        else:
            f0[t_i] = float(freqs[b])

    with np.errstate(divide="ignore", invalid="ignore"):
        midi_raw = np.where(
            f0 > 0,
            np.rint(69.0 + 12.0 * np.log2(np.maximum(f0, 1.0) / 440.0)),
            -1,
        ).astype(int)

    valid = (
        (midi_raw >= 24)
        & (midi_raw <= 108)
        & (voiced_prob >= min_voiced_prob)
        & (rms_db >= min_rms_db)
    )
    if not np.any(valid):
        return []

    smooth_midi = median_filter(np.where(valid, midi_raw, -1), size=3, mode="nearest")
    labels = np.where(valid & (smooth_midi >= 24), smooth_midi, -1)

    # Spectral flux for repeated-pitch re-attack detection
    flux = np.zeros(n_frames, dtype=np.float64)
    diff_mag = np.maximum(0.0, mag[:, 1:] - mag[:, :-1])
    flux[1:] = np.mean(diff_mag, axis=0)
    flux_thresh = max(1e-4, float(np.percentile(flux, 88)) * 0.9)

    notes: list[dict[str, Any]] = []
    start = 0
    for idx in range(1, n_frames + 1):
        reattack = (
            idx < n_frames
            and labels[idx] == labels[start]
            and labels[start] >= 0
            and (times[idx] - times[start]) >= 0.14
            and flux[idx] >= flux_thresh
            and rms_db[idx] > rms_db[idx - 1] + 2.5
        )
        if idx < n_frames and labels[idx] == labels[start] and not reattack:
            continue
        if labels[start] >= 0:
            dur = float(times[idx - 1] - times[start] + hop_sec)
            if dur >= min_dur_sec:
                notes.append(
                    {
                        "t": round(float(times[start]), 4),
                        "d": round(min(max_dur_sec, dur), 4),
                        "midi": int(labels[start]),
                        "string": 0,
                        "fret": 0,
                        "layer": layer,
                        "confidence": round(float(np.mean(voiced_prob[start:idx])), 3),
                    }
                )
        start = idx
    return notes


def extract_piano_skyline_notes(
    audio_mono: np.ndarray,
    sr: int,
    *,
    min_rms_db: float = -38.0,
    min_gap_sec: float = 0.08,
) -> list[dict[str, Any]]:
    """Extract a playable top-line piano melody via onset-gated CQT skyline peaks."""
    if len(audio_mono) < 2048:
        return []
    peak_amp = float(np.max(np.abs(audio_mono)))
    peak_dbfs = 20.0 * math.log10(peak_amp + 1e-12)
    if peak_dbfs < min(min_rms_db, -72.0):
        return []
    target_sr = 22050
    if sr != target_sr:
        y = librosa.resample(
            audio_mono.astype(np.float32), orig_sr=sr, target_sr=target_sr
        )
    else:
        y = audio_mono.astype(np.float32, copy=False)

    hop_length = 512
    cqt = np.abs(
        librosa.cqt(
            y,
            sr=target_sr,
            hop_length=hop_length,
            fmin=librosa.midi_to_hz(36),
            n_bins=60,  # C2 (36) to B6 (95)
            bins_per_octave=12,
        )
    )
    if cqt.size == 0 or cqt.shape[1] < 4:
        return []
    cqt_abs_db = librosa.amplitude_to_db(cqt, ref=1.0)
    cqt_peak = float(np.max(cqt_abs_db))
    cqt_med = float(np.median(cqt_abs_db))
    if cqt_peak < -70.0 or (cqt_peak - cqt_med) < 10.0:
        return []
    cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0][: cqt.shape[1]]
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-9))

    onset_frames = librosa.onset.onset_detect(
        y=y,
        sr=target_sr,
        hop_length=hop_length,
        backtrack=False,
        delta=0.12,
        wait=max(2, int(round(min_gap_sec * target_sr / hop_length))),
    )
    if len(onset_frames) == 0:
        return []
    times = librosa.frames_to_time(
        np.arange(cqt.shape[1]), sr=target_sr, hop_length=hop_length
    )

    notes: list[dict[str, Any]] = []
    for k, f_idx in enumerate(onset_frames):
        if f_idx >= cqt.shape[1]:
            continue
        win_end = min(cqt.shape[1], f_idx + 4)
        if float(np.max(rms_db[f_idx:win_end])) < min_rms_db:
            continue
        profile = np.mean(cqt_db[:, f_idx:win_end], axis=1)
        peak_val = float(np.max(profile))
        if peak_val < -34.0:
            continue
        # Find local spectral peaks within 10 dB of the strongest bin, prefer upper melody
        strong_bins = [
            b
            for b in range(len(profile))
            if profile[b] >= peak_val - 9.0
            and (b == 0 or profile[b] >= profile[b - 1])
            and (b == len(profile) - 1 or profile[b] >= profile[b + 1])
        ]
        if not strong_bins:
            strong_bins = [int(np.argmax(profile))]
        # Filter out obvious 2nd harmonics (bin - 12 is stronger by >= 2 dB)
        melody_bins = [
            b
            for b in strong_bins
            if not (b >= 12 and profile[b - 12] >= profile[b] + 2.0)
        ] or strong_bins
        # Pick the highest prominent melody note (skyline)
        chosen_bin = max(melody_bins)
        midi = 36 + int(chosen_bin)
        t_start = float(times[f_idx])
        next_t = (
            float(times[onset_frames[k + 1]])
            if k + 1 < len(onset_frames) and onset_frames[k + 1] < len(times)
            else min(float(times[-1]), t_start + 1.2)
        )
        dur = max(0.12, min(2.2, next_t - t_start))
        if notes and t_start - float(notes[-1]["t"]) < min_gap_sec:
            continue
        notes.append(
            {
                "t": round(t_start, 4),
                "d": round(dur, 4),
                "midi": midi,
                "string": 0,
                "fret": 0,
                "layer": "piano_lead",
                "confidence": round(min(1.0, max(0.2, (peak_val + 40.0) / 40.0)), 3),
            }
        )
    return notes


def extract_familiar_chord_notes(
    harmonic_wav: Path,
    phrase_start: float,
    phrase_end: float,
    open_midi: Sequence[int],
    beats: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Emit familiar, real-time playable guitar chord shapes over a harmonic phrase."""
    if not harmonic_wav.is_file() or phrase_end - phrase_start < 0.5:
        return []
    opened = tuple(int(p) for p in open_midi)
    if len(opened) != 6:
        return []

    # Chord change slots: every bar (or every 2 seconds if no beats)
    bar_times = [
        float(b["time"])
        for b in (beats or [])
        if int(b.get("measure", -1)) > 0
        and phrase_start - 0.05 <= float(b["time"]) < phrase_end - 0.35
    ]
    if not bar_times:
        step = 2.0
        n_steps = max(1, int((phrase_end - phrase_start) / step))
        bar_times = [phrase_start + i * step for i in range(n_steps)]

    out_notes: list[dict[str, Any]] = []
    with sf.SoundFile(str(harmonic_wav)) as audio:
        total_dur = len(audio) / float(audio.samplerate)
        for idx, t0 in enumerate(bar_times):
            t1 = min(
                total_dur,
                phrase_end,
                bar_times[idx + 1] if idx + 1 < len(bar_times) else phrase_end,
            )
            if t1 - t0 < 0.45:
                continue
            try:
                support, bass, rms = _window_pitch_evidence(
                    audio, t0, t1, relative_floor=0.12
                )
            except ValueError:
                continue
            if rms < 0.008:
                continue
            harm = _keyboard_harmony(support, bass)
            if harm is None:
                continue
            classes, bass_pc = harm
            grip = _compact_keyboard_grip(classes, bass_pc, opened)
            if grip is None:
                # Fallback: pick any open fingering matching root+third
                for open_fs in OPEN_FINGERINGS:
                    pitches = [op + f for op, f in zip(opened, open_fs) if f >= 0]
                    pcs = {p % 12 for p in pitches}
                    if pcs.issubset(classes) and len(pcs) >= 3:
                        grip = list(open_fs)
                        break
            if grip is None:
                continue
            if any(
                f > 0 and finger < 1 for f, finger in zip(grip, chord_fingers(grip))
            ):
                continue
            dur = round(min(2.5, max(0.35, (t1 - t0) * 0.85)), 4)
            for s, f in enumerate(grip):
                if f < 0:
                    continue
                out_notes.append(
                    {
                        "t": round(float(t0), 4),
                        "d": dur,
                        "string": int(s),
                        "fret": int(f),
                        "midi": int(opened[s] + f),
                        "layer": "rhythm_chord",
                    }
                )
    return out_notes


def select_spotlight_phrases(
    phrase_scores: list[dict[str, float]],
    *,
    switch_penalty: float = 0.28,
) -> list[str]:
    """Select a smooth, globally optimal sequence of spotlight roles via Viterbi DP."""
    if not phrase_scores:
        return []
    roles = list(SPOTLIGHT_ROLES)
    n = len(phrase_scores)
    dp = np.full((n, len(roles)), -1e9, dtype=np.float64)
    back = np.zeros((n, len(roles)), dtype=int)

    for r_idx, role in enumerate(roles):
        dp[0, r_idx] = float(phrase_scores[0].get(role, -1.0))

    for i in range(1, n):
        for r_idx, role in enumerate(roles):
            emit = float(phrase_scores[i].get(role, -1.0))
            best_prev = 0
            best_val = -1e12
            for p_idx in range(len(roles)):
                pen = 0.0 if p_idx == r_idx else switch_penalty
                val = dp[i - 1, p_idx] + emit - pen
                if val > best_val:
                    best_val = val
                    best_prev = p_idx
            dp[i, r_idx] = best_val
            back[i, r_idx] = best_prev

    path = [0] * n
    path[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 2, -1, -1):
        path[i] = int(back[i + 1, path[i + 1]])
    return [roles[idx] for idx in path]


def _score_candidate_phrase(
    notes: list[dict[str, Any]],
    dur: float,
    rms_db: float,
    *,
    role_priority: float,
    ideal_nps: tuple[float, float] = (0.7, 5.5),
) -> float:
    if dur <= 0.0 or not notes or rms_db < -42.0:
        return -1.0
    nps = len(notes) / float(dur)
    if nps < 0.25:
        return -0.6
    # Fun-to-play density curve (peaks in 0.8..5.0 notes/sec)
    lo, hi = ideal_nps
    if nps < lo:
        dens_score = 0.5 + 0.5 * (nps / lo)
    elif nps <= hi:
        dens_score = 1.0
    else:
        dens_score = max(0.4, 1.0 - 0.1 * (nps - hi))
    uniq_pitches = len({int(n["midi"]) for n in notes})
    variety = min(1.0, uniq_pitches / 4.0)
    loudness = min(1.0, max(0.0, (rms_db + 40.0) / 26.0))
    return round(
        role_priority + 0.65 * dens_score + 0.45 * variety + 0.40 * loudness, 4
    )


def _match_channels(src: np.ndarray, ref_shape: tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(src, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_target = ref_shape[0]
    if len(arr) < n_target:
        pad = np.zeros((n_target - len(arr), arr.shape[1]), dtype=np.float32)
        arr = np.vstack([arr, pad])
    elif len(arr) > n_target:
        arr = arr[:n_target]
    if len(ref_shape) == 1:
        return np.mean(arr, axis=1)
    if arr.shape[1] == ref_shape[1]:
        return arr
    mono = np.mean(arr, axis=1, keepdims=True)
    return np.repeat(mono, ref_shape[1], axis=1)


def classify_vocal_phrase_singing(
    vocal_mono: np.ndarray,
    sr: int,
    t0: float,
    t1: float,
    phrase_notes: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Screen a vocal phrase into sung melody, looped chant, spoken banter, or low SNR."""
    from scipy.signal import stft

    rms_db = _stem_rms_db(vocal_mono, sr, t0, t1)
    if rms_db < -42.0 or not phrase_notes:
        return {
            "disposition": "low_snr",
            "rms_db": round(rms_db, 2),
            "pitch_slope_st_per_sec": 0.0,
            "loop_corr": 0.0,
        }

    i0 = max(0, int(round(t0 * sr)))
    i1 = min(len(vocal_mono), int(round(t1 * sr)))
    seg = vocal_mono[i0:i1].astype(np.float32, copy=False)
    if len(seg) < 2048:
        return {
            "disposition": "low_snr",
            "rms_db": round(rms_db, 2),
            "pitch_slope_st_per_sec": 0.0,
            "loop_corr": 0.0,
        }

    target_sr = 16000
    y = (
        librosa.resample(seg, orig_sr=sr, target_sr=target_sr)
        if sr != target_sr
        else seg
    )
    hop = 256
    nfft = 2048
    freqs, _, zxx = stft(
        y,
        fs=target_sr,
        window="hann",
        nperseg=1024,
        noverlap=1024 - hop,
        nfft=nfft,
    )
    mag = np.abs(zxx)
    lo_b = max(1, int(math.floor(95.0 * nfft / float(target_sr))))
    hi_b = min(mag.shape[0] - 2, int(math.ceil(900.0 * nfft / float(target_sr))))
    band = mag[lo_b : hi_b + 1, :]
    if band.size == 0 or band.shape[1] < 4:
        return {
            "disposition": "accepted_sung",
            "rms_db": round(rms_db, 2),
            "pitch_slope_st_per_sec": 0.0,
            "loop_corr": 0.0,
        }

    peaks = np.argmax(band, axis=0) + lo_b
    peak_vals = band[peaks - lo_b, np.arange(band.shape[1])]
    med_vals = np.median(band, axis=0) + 1e-9
    tonal_mask = (peak_vals / med_vals) >= 4.0
    f0_hz = freqs[peaks]
    with np.errstate(divide="ignore", invalid="ignore"):
        midi_track = np.where(
            tonal_mask & (f0_hz > 0),
            69.0 + 12.0 * np.log2(np.maximum(f0_hz, 1.0) / 440.0),
            np.nan,
        )
    valid_diffs: list[float] = []
    dt_frame = float(hop) / float(target_sr)
    for idx in range(1, len(midi_track)):
        if np.isfinite(midi_track[idx]) and np.isfinite(midi_track[idx - 1]):
            step = abs(float(midi_track[idx] - midi_track[idx - 1]))
            if step <= 4.0:
                valid_diffs.append(step / dt_frame)
    med_slope = float(np.median(valid_diffs)) if valid_diffs else 0.0
    tonal_ratio = float(np.mean(tonal_mask))
    mean_note_dur = float(np.mean([float(n.get("d", 0.1)) for n in phrase_notes]))

    # Check cycle envelope recurrence (1.2s..4.5s) to rescue repeating vocal chants/loops
    loop_corr = 0.0
    env_hop = 320  # 50 Hz envelope
    env = librosa.feature.rms(y=y, frame_length=640, hop_length=env_hop)[0]
    if len(env) >= 130:
        e_norm = env - float(np.mean(env))
        denom = float(np.dot(e_norm, e_norm)) + 1e-12
        for lag in range(60, min(len(e_norm) // 2, 225)):
            c = float(np.dot(e_norm[:-lag], e_norm[lag:])) / denom
            if c > loop_corr:
                loop_corr = c

    is_gliding_speech = (med_slope >= 14.0 and mean_note_dur < 0.28) or (
        tonal_ratio < 0.22 and mean_note_dur < 0.24
    )
    if is_gliding_speech and loop_corr >= 0.70:
        disposition = "rescued_vocal_loop"
    elif is_gliding_speech:
        disposition = "vetoed_speech"
    else:
        disposition = "accepted_sung"

    return {
        "disposition": disposition,
        "rms_db": round(rms_db, 2),
        "pitch_slope_st_per_sec": round(med_slope, 2),
        "tonal_ratio": round(tonal_ratio, 3),
        "loop_corr": round(loop_corr, 3),
    }


def apply_spotlight_arrangement(
    guitar_notes: list[dict[str, Any]],
    guitar_audio: np.ndarray,
    sample_rate: int,
    *,
    stems: dict[str, str] | None,
    beats: Sequence[dict[str, Any]] | None,
    open_midi: Sequence[int],
    work_dir: Path,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """Build a single-lane, fun-to-play multi-instrument spotlight arrangement."""
    from src.ml.lead_tab_refiner import (
        sanitize_same_string_intervals,
        viterbi_decode_fretboard,
    )

    duration = len(guitar_audio) / float(sample_rate)
    phrases = build_spotlight_phrases(duration, beats)
    stems = stems or {}
    work_dir.mkdir(parents=True, exist_ok=True)

    # Load available separated stems
    stem_arrays: dict[str, np.ndarray] = {}
    stem_mono: dict[str, np.ndarray] = {}
    for role in ("guitar", "piano", "other", "vocals", "bass"):
        p_str = stems.get(role)
        if not p_str:
            continue
        p = Path(p_str)
        if not p.is_file():
            continue
        arr, s_sr = sf.read(str(p), dtype="float32", always_2d=True)
        if s_sr != sample_rate:
            continue
        stem_arrays[role] = _match_channels(arr, guitar_audio.shape)
        stem_mono[role] = phase_safe_stereo_to_mono(arr)

    # Extract full-track candidate note streams for non-guitar spotlight voices
    piano_all = (
        extract_piano_skyline_notes(stem_mono["piano"], sample_rate)
        if "piano" in stem_mono
        else []
    )
    sax_all = (
        extract_monophonic_stem_notes(
            stem_mono["other"],
            sample_rate,
            fmin_hz=110.0,
            fmax_hz=1200.0,
            layer="sax_lead",
            min_voiced_prob=0.45,
            min_rms_db=-38.0,
        )
        if "other" in stem_mono
        else []
    )
    vocal_all = (
        extract_monophonic_stem_notes(
            stem_mono["vocals"],
            sample_rate,
            fmin_hz=110.0,
            fmax_hz=1050.0,
            layer="vocal_lead",
            min_voiced_prob=0.55,
            min_rms_db=-36.0,
        )
        if "vocals" in stem_mono
        else []
    )
    bass_all = (
        extract_monophonic_stem_notes(
            stem_mono["bass"],
            sample_rate,
            fmin_hz=36.0,
            fmax_hz=260.0,
            layer="bass_groove",
            min_voiced_prob=0.42,
            min_rms_db=-34.0,
        )
        if "bass" in stem_mono
        else []
    )

    # Prepare harmonic reference WAV for fallback familiar chords
    chord_src_wav: Path | None = None
    for cand_role in ("piano", "guitar", "other"):
        if cand_role in stems and Path(stems[cand_role]).is_file():
            chord_src_wav = Path(stems[cand_role])
            break

    def _slice_notes(
        src: list[dict[str, Any]], t0: float, t1: float
    ) -> list[dict[str, Any]]:
        return [dict(n) for n in src if t0 <= float(n["t"]) < t1]

    phrase_candidates: list[dict[str, list[dict[str, Any]]]] = []
    phrase_scores: list[dict[str, float]] = []
    vocal_dispositions: list[dict[str, Any]] = []

    for t0, t1 in phrases:
        dur = t1 - t0
        g_notes = _slice_notes(guitar_notes, t0, t1)
        p_notes = _slice_notes(piano_all, t0, t1)
        s_notes = _slice_notes(sax_all, t0, t1)
        v_notes = _slice_notes(vocal_all, t0, t1)
        b_notes = _slice_notes(bass_all, t0, t1)

        vocal_screen: dict[str, Any] = {"disposition": "low_snr"}
        if "vocals" in stem_mono and v_notes:
            vocal_screen = classify_vocal_phrase_singing(
                stem_mono["vocals"], sample_rate, t0, t1, v_notes
            )
            if vocal_screen["disposition"] == "vetoed_speech":
                v_notes = []
        vocal_dispositions.append({"start": t0, "end": t1, **vocal_screen})

        g_rms = _stem_rms_db(
            stem_mono.get("guitar", phase_safe_stereo_to_mono(guitar_audio)),
            sample_rate,
            t0,
            t1,
        )
        p_rms = (
            _stem_rms_db(stem_mono["piano"], sample_rate, t0, t1)
            if "piano" in stem_mono
            else -100.0
        )
        s_rms = (
            _stem_rms_db(stem_mono["other"], sample_rate, t0, t1)
            if "other" in stem_mono
            else -100.0
        )
        v_rms = (
            _stem_rms_db(stem_mono["vocals"], sample_rate, t0, t1)
            if "vocals" in stem_mono
            else -100.0
        )
        b_rms = (
            _stem_rms_db(stem_mono["bass"], sample_rate, t0, t1)
            if "bass" in stem_mono
            else -100.0
        )

        c_notes: list[dict[str, Any]] = []
        # Only compute fallback familiar chords when upper melodies are sparse
        if chord_src_wav is not None and max(
            len(g_notes), len(p_notes), len(s_notes)
        ) < max(2, int(dur * 0.5)):
            c_notes = extract_familiar_chord_notes(
                chord_src_wav, t0, t1, open_midi, beats
            )

        scores = {
            "guitar_lead": _score_candidate_phrase(
                g_notes, dur, g_rms, role_priority=1.15
            ),
            "piano_lead": _score_candidate_phrase(
                p_notes, dur, p_rms, role_priority=0.92
            ),
            "sax_lead": _score_candidate_phrase(
                s_notes, dur, s_rms, role_priority=0.94
            ),
            "vocal_lead": _score_candidate_phrase(
                v_notes, dur, v_rms, role_priority=0.84
            ),
            "bass_groove": _score_candidate_phrase(
                b_notes, dur, b_rms, role_priority=0.68
            ),
            "rhythm_chord": _score_candidate_phrase(
                c_notes,
                dur,
                max(p_rms, g_rms, s_rms),
                role_priority=0.45,
                ideal_nps=(0.3, 4.0),
            ),
        }
        phrase_candidates.append(
            {
                "guitar_lead": g_notes,
                "piano_lead": p_notes,
                "sax_lead": s_notes,
                "vocal_lead": v_notes,
                "bass_groove": b_notes,
                "rhythm_chord": c_notes,
            }
        )
        phrase_scores.append(scores)

    chosen_roles = select_spotlight_phrases(phrase_scores, switch_penalty=0.28)

    # Stitch phrases cleanly, octave-fold non-guitar phrases, and decode comfortable frets
    stitched: list[dict[str, Any]] = []
    guide_audio = np.zeros_like(guitar_audio, dtype=np.float32)
    role_counts: dict[str, int] = {r: 0 for r in SPOTLIGHT_ROLES}
    role_seconds: dict[str, float] = {r: 0.0 for r in SPOTLIGHT_ROLES}
    spotlight_map: list[dict[str, Any]] = []
    inserted_count = 0

    stem_key_for_role = {
        "guitar_lead": "guitar",
        "piano_lead": "piano",
        "sax_lead": "other",
        "vocal_lead": "vocals",
        "bass_groove": "bass",
        "rhythm_chord": "piano",
    }

    fade_samples = min(int(0.06 * sample_rate), max(1, len(guitar_audio) // 20))
    for (t0, t1), role, cands, sc in zip(
        phrases, chosen_roles, phrase_candidates, phrase_scores
    ):
        notes = cands[role]
        # If the winning role has no notes (e.g. silent intro/outro), keep guitar if any
        if not notes and cands["guitar_lead"]:
            role = "guitar_lead"
            notes = cands["guitar_lead"]

        if role == "guitar_lead":
            for n in notes:
                n.setdefault("layer", "guitar_lead")
            stitched.extend(notes)
        elif role == "rhythm_chord":
            stitched.extend(notes)
            inserted_count += len(notes)
        elif notes:
            center_midi = 55.0 if role == "bass_groove" else 64.0
            folded = fold_phrase_pitches_to_guitar(
                notes, open_midi, target_center_midi=center_midi, max_fret=18
            )
            decoded = viterbi_decode_fretboard(
                folded,
                open_midi=list(open_midi),
                preferred_fret_center=5.5 if role == "bass_groove" else 7.5,
                max_fret=18,
            )
            stitched.extend(decoded)
            inserted_count += len(decoded)

        role_counts[role] = role_counts.get(role, 0) + len(notes)
        role_seconds[role] = round(role_seconds.get(role, 0.0) + (t1 - t0), 2)
        spotlight_map.append(
            {
                "start": t0,
                "end": t1,
                "role": role,
                "notes": len(notes),
                "score": sc.get(role, -1.0),
            }
        )

        # Blend active spotlight stem into guide_audio with smooth crossfade
        i0 = max(0, int(round(t0 * sample_rate)))
        i1 = min(len(guide_audio), int(round(t1 * sample_rate)))
        if i1 > i0:
            s_key = stem_key_for_role.get(role, "guitar")
            src = stem_arrays.get(s_key, guitar_audio)
            seg = src[i0:i1].copy()
            f_len = min(fade_samples, len(seg) // 4)
            if f_len > 1:
                ramp = np.linspace(0.0, 1.0, f_len, dtype=np.float32)
                if seg.ndim == 2:
                    ramp = ramp[:, None]
                seg[:f_len] *= ramp
                seg[-f_len:] *= ramp[::-1]
            guide_audio[i0:i1] += seg

    # De-mud high-fret wound-string notes and lock outlier jumps to local hand boxes
    stitched, demudded = demud_high_wound_notes(stitched, open_midi)
    stitched, reboxed = lock_phrase_hand_box(stitched, open_midi)
    stitched = sanitize_same_string_intervals(stitched)
    from src.ml.tab_note_utils import clip_note_bend

    for note in stitched:
        clip_note_bend(note)

    report = {
        "mode": "spotlight",
        "status": "spotlight_arranged" if inserted_count > 0 else "guitar_preserved",
        "inserted": inserted_count,
        "demudded_wound_notes": demudded,
        "reboxed_jump_notes": reboxed,
        "paired_guide_audio": inserted_count > 0,
        "role_note_counts": role_counts,
        "role_seconds": role_seconds,
        "vocal_dispositions": vocal_dispositions,
        "phrases": spotlight_map,
    }
    return stitched, (guide_audio if inserted_count > 0 else guitar_audio), report
