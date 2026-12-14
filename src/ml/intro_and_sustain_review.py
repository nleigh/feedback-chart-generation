"""Stem-contrast intro screening and sustained-pitch coverage diagnostics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from src.ml.guitar_acoustics import (
    STANDARD_OPEN_MIDI,
    _as_channels_first,
    _power_rfft_spectrum,
    _stereo_rms_db,
)
from src.ml.tab_note_utils import note_dur, note_fret, note_string, note_time


def _slice_audio(
    audio: np.ndarray | None, sample_rate: int, start_sec: float, end_sec: float
) -> np.ndarray | None:
    if audio is None or audio.size == 0 or end_sec <= start_sec:
        return None
    ch = _as_channels_first(audio)
    n_samples = ch.shape[1]
    s0 = max(0, min(n_samples, int(round(start_sec * sample_rate))))
    s1 = max(s0, min(n_samples, int(round(end_sec * sample_rate))))
    if s1 - s0 <= 0:
        return None
    return ch[:, s0:s1]


def _harmonic_comb_metrics(
    channels_seg: np.ndarray | None,
    sample_rate: int,
    *,
    fmin_hz: float = 75.0,
    fmax_hz: float = 1350.0,
) -> tuple[float, float, float]:
    """Return ``(rms_db, spectral_crest_db, harmonic_comb_db)`` for a segment.

    ``spectral_crest_db`` measures the 99th-to-50th percentile dB spread in the
    guitar band; ``harmonic_comb_db`` measures the strongest harmonic series
    (f0 + 2*f0 + 3*f0) above neighboring off-harmonic bins, distinguishing
    pitched guitar strings (including quiet guitar under drums or speech) from
    broadband percussion, crowd noise, or unpitched speech formants.
    """
    if channels_seg is None or channels_seg.size == 0 or channels_seg.shape[1] < 512:
        return -120.0, 0.0, 0.0
    rms_db = _stereo_rms_db(channels_seg)
    if rms_db <= -110.0:
        return rms_db, 0.0, 0.0

    # Sample up to 6 evenly spaced 185 ms Hann windows across the segment
    win_len = min(channels_seg.shape[1], max(1024, int(round(0.185 * sample_rate))))
    n_fft = max(4096, 1 << int(math.ceil(math.log2(win_len))))
    n_fft = min(n_fft, 16384)
    hann = np.hanning(win_len).astype(np.float32)
    max_start = max(0, channels_seg.shape[1] - win_len)
    starts = (
        np.linspace(
            0,
            max_start,
            num=min(6, max(1, max_start // max(1, win_len // 2) + 1)),
            dtype=int,
        )
        if max_start > 0
        else np.array([0], dtype=int)
    )

    bin_hz = float(sample_rate) / float(n_fft)
    lo_b = max(2, int(math.floor(fmin_hz / bin_hz)))
    hi_b = min(n_fft // 2 - 4, int(math.ceil(fmax_hz / bin_hz)))
    if hi_b <= lo_b + 8:
        return rms_db, 0.0, 0.0

    best_crest = 0.0
    best_comb = 0.0
    # Candidate MIDI pitches E2 (40) .. E6 (88)
    cand_midis = range(38, 89)

    for st in starts:
        chunk = channels_seg[:, int(st) : int(st) + win_len]
        padded = np.zeros((chunk.shape[0], n_fft), dtype=np.float32)
        padded[:, : chunk.shape[1]] = chunk * hann[np.newaxis, : chunk.shape[1]]
        specs = np.abs(np.fft.rfft(padded, axis=-1)) / max(1.0, float(win_len) * 0.5)
        pwr = np.sqrt(np.mean(np.square(specs, dtype=np.float64), axis=0))
        band = pwr[lo_b : hi_b + 1]
        med_amp = float(np.median(band)) + 1e-9
        p99_amp = float(np.percentile(band, 99)) + 1e-9
        crest_db = 20.0 * math.log10(p99_amp / med_amp)
        best_crest = max(best_crest, crest_db)

        for midi_p in cand_midis:
            f0 = 440.0 * (2.0 ** ((float(midi_p) - 69.0) / 12.0))
            if f0 < fmin_hz or f0 > fmax_hz:
                continue
            harm_amps: list[float] = []
            bg_amps: list[float] = []
            for h_idx in (1, 2, 3):
                fh = f0 * float(h_idx)
                if fh >= sample_rate * 0.45:
                    break
                b_center = int(round(fh / bin_hz))
                rad = max(1, int(round((fh * 0.022) / bin_hz)))
                b0 = max(1, b_center - rad)
                b1 = min(len(pwr) - 1, b_center + rad + 1)
                harm_amps.append(float(np.max(pwr[b0:b1])))

                # Off-harmonic guard bands (~quarter-tone / semitone away)
                off_lo = max(1, int(round((fh * 0.91) / bin_hz)))
                off_hi = min(len(pwr) - 1, int(round((fh * 1.09) / bin_hz)))
                ring: list[float] = []
                if off_lo < b0:
                    ring.extend(pwr[off_lo:b0].tolist())
                if b1 < off_hi:
                    ring.extend(pwr[b1:off_hi].tolist())
                if ring:
                    bg_amps.append(float(np.median(ring)))

            if len(harm_amps) >= 2 and harm_amps[0] > med_amp * 1.8:
                # Require at least one upper partial so pure hum / sub-kick doesn't score as guitar
                upper_max = max(harm_amps[1:])
                if upper_max >= harm_amps[0] * 0.06:
                    harm_sum = harm_amps[0] + 0.7 * upper_max
                    bg_ref = (
                        float(np.median(bg_amps)) if bg_amps else med_amp
                    ) * 1.7 + 1e-9
                    comb_db = 20.0 * math.log10((harm_sum + 1e-9) / bg_ref)
                    best_comb = max(best_comb, comb_db)

    return round(rms_db, 2), round(best_crest, 2), round(best_comb, 2)


def _note_band_db(
    channels_seg: np.ndarray | None, sample_rate: int, midi_pitch: int
) -> float:
    """Measure phase-safe dBFS energy around ``midi_pitch`` fundamental + 2nd partial."""
    if channels_seg is None or channels_seg.size == 0 or channels_seg.shape[1] < 128:
        return -120.0
    win_len = channels_seg.shape[1]
    window = np.hanning(win_len).astype(np.float32)
    spec = _power_rfft_spectrum(channels_seg, window)
    bin_hz = float(sample_rate) / float(max(1, win_len))
    f0 = 440.0 * (2.0 ** ((float(midi_pitch) - 69.0) / 12.0))
    energy = 0.0
    for mult, weight in ((1.0, 1.0), (2.0, 0.5)):
        fh = f0 * mult
        if fh >= sample_rate * 0.46:
            continue
        rad = max(1, int(math.ceil((fh * 0.035) / max(bin_hz, 1e-6))))
        center = int(round(fh / max(bin_hz, 1e-6)))
        lo = max(1, center - rad)
        hi = min(len(spec), center + rad + 1)
        if hi > lo:
            pk = float(np.max(spec[lo:hi]))
            energy += weight * (pk * pk)
    return round(10.0 * math.log10(energy + 1e-12), 2)


def load_stems_audio_map(
    stems_map: dict[str, str] | None,
) -> dict[str, tuple[np.ndarray, int]]:
    """Load available separated stem WAVs lazily into ``(channels_first, sr)``."""
    loaded: dict[str, tuple[np.ndarray, int]] = {}
    if not isinstance(stems_map, dict):
        return loaded
    for role in ("guitar", "bass", "drums", "vocals", "piano", "other"):
        raw = stems_map.get(role)
        if not raw:
            continue
        path = Path(raw)
        if not path.is_file():
            continue
        try:
            arr, sr = sf.read(str(path), dtype="float32", always_2d=True)
            loaded[role] = (_as_channels_first(arr), int(sr))
        except (OSError, RuntimeError, ValueError):
            continue
    return loaded


def screen_loop_build_window(
    target_seg: np.ndarray,
    sample_rate: int,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    guitar_seg: np.ndarray | None = None,
    drums_seg: np.ndarray | None = None,
    vocals_seg: np.ndarray | None = None,
    piano_seg: np.ndarray | None = None,
    other_seg: np.ndarray | None = None,
    mix_seg: np.ndarray | None = None,
) -> dict[str, Any]:
    """Decide whether a candidate loop-build window has genuine pitched guitar support.

    Suppresses false guitar build notes on:
    - Near-silent separation residue (``< -78 dBFS``),
    - Drum-only openings (loud ``drums``, silent/bleed-only ``guitar``),
    - Piano-led openings (``piano`` >= 18 dB above ``guitar`` while ``guitar < -68 dBFS``),
    - Spoken-only intros/interviews (``vocals`` >= 18 dB above ``guitar`` with no guitar harmonics),
    - Crowd/broadband noise in ``other`` (low harmonic comb).

    Preserves:
    - Quiet genuine guitar under loud drums/kick (``guitar >= -72 dBFS`` with harmonic partials),
    - Guitar playing under speech (``guitar >= -72 dBFS`` with harmonic partials),
    - Misrouted tonal guitar loops in ``other`` (strong harmonic comb, not dominated by drums/piano/vocals).
    """
    fmin_hz = max(65.0, 440.0 * (2.0 ** ((float(min(open_midi)) - 69.0) / 12.0)) * 0.92)
    t_ch = _as_channels_first(target_seg)
    target_rms, target_crest, target_comb = _harmonic_comb_metrics(
        t_ch, sample_rate, fmin_hz=fmin_hz
    )
    g_rms, g_crest, g_comb = (
        _harmonic_comb_metrics(
            _as_channels_first(guitar_seg), sample_rate, fmin_hz=fmin_hz
        )
        if guitar_seg is not None
        else (target_rms, target_crest, target_comb)
    )
    d_rms = (
        _stereo_rms_db(_as_channels_first(drums_seg))
        if drums_seg is not None
        else -120.0
    )
    v_rms = (
        _stereo_rms_db(_as_channels_first(vocals_seg))
        if vocals_seg is not None
        else -120.0
    )
    p_rms = (
        _stereo_rms_db(_as_channels_first(piano_seg))
        if piano_seg is not None
        else -120.0
    )
    o_rms, o_crest, o_comb = (
        _harmonic_comb_metrics(
            _as_channels_first(other_seg), sample_rate, fmin_hz=fmin_hz
        )
        if other_seg is not None
        else (-120.0, 0.0, 0.0)
    )
    m_rms = (
        _stereo_rms_db(_as_channels_first(mix_seg))
        if mix_seg is not None
        else max(target_rms, g_rms, d_rms, v_rms, p_rms, o_rms)
    )

    has_guitar_harmonics = g_comb >= 7.5 and g_crest >= 11.0
    has_recovered_other_loop = (
        other_seg is not None
        and o_rms >= -55.0
        and o_comb >= 10.5
        and o_crest >= 14.0
        and max(d_rms, p_rms, v_rms) - o_rms <= 6.0
    )

    allow = True
    classification = "guitar_supported"

    if guitar_seg is None:
        if target_rms < -78.0:
            allow = False
            classification = "silent"
        elif target_comb < 5.5 and target_crest < 9.5 and target_rms < -45.0:
            allow = False
            classification = "unpitched_noise"
    else:
        if g_rms < -76.0:
            if has_recovered_other_loop:
                allow = True
                classification = "recovered_other_loop"
            elif p_rms >= -58.0 and p_rms >= max(d_rms, v_rms) - 3.0:
                allow = False
                classification = "piano_led"
            elif d_rms >= -58.0 and d_rms >= v_rms - 3.0:
                allow = False
                classification = "drum_only"
            elif v_rms >= -58.0:
                allow = False
                classification = "speech_only"
            elif o_rms >= -58.0:
                allow = False
                classification = "crowd_or_noise"
            else:
                allow = False
                classification = "silent"
        elif p_rms - g_rms >= 18.0 and g_rms < -66.0:
            allow = False
            classification = "piano_led"
        elif d_rms - g_rms >= 20.0 and not has_guitar_harmonics:
            allow = False
            classification = "drum_only"
        elif v_rms - g_rms >= 18.0 and not has_guitar_harmonics:
            allow = False
            classification = "speech_only"
        elif (
            not has_guitar_harmonics
            and g_rms < -64.0
            and max(d_rms, v_rms, p_rms) >= -45.0
        ):
            if d_rms >= max(v_rms, p_rms):
                classification = "drum_only"
            elif p_rms >= v_rms:
                classification = "piano_led"
            else:
                classification = "speech_only"
            allow = False
        else:
            if v_rms >= -42.0 and g_rms >= -72.0 and has_guitar_harmonics:
                classification = "guitar_under_speech"
            elif g_rms < -50.0 and has_guitar_harmonics:
                classification = "quiet_guitar_supported"
            else:
                classification = "guitar_supported"

    return {
        "allow_guitar_build": allow,
        "classification": classification,
        "target_rms_db": round(target_rms, 2),
        "guitar_rms_db": round(g_rms, 2),
        "drums_rms_db": round(d_rms, 2),
        "vocals_rms_db": round(v_rms, 2),
        "piano_rms_db": round(p_rms, 2),
        "other_rms_db": round(o_rms, 2),
        "mix_rms_db": round(m_rms, 2),
        "guitar_crest_db": round(g_crest, 2),
        "guitar_harmonic_comb_db": round(g_comb, 2),
        "has_guitar_harmonics": bool(has_guitar_harmonics),
    }


def review_intro_and_sustained_coverage(
    notes: list[dict[str, Any]],
    *,
    sample_rate: int,
    duration: float,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    guitar_audio: np.ndarray | None = None,
    bass_audio: np.ndarray | None = None,
    mix_audio: np.ndarray | None = None,
    drums_audio: np.ndarray | None = None,
    vocals_audio: np.ndarray | None = None,
    piano_audio: np.ndarray | None = None,
    other_audio: np.ndarray | None = None,
    intro_horizon_sec: float = 35.0,
) -> dict[str, Any]:
    """Flag false non-guitar intro notes and sustained guitar pitches missing chart coverage.

    Review-only check (``auto_edits_applied=False``): compares ``mix``, ``guitar``,
    and ``bass`` (plus ``drums``/``vocals``/``piano`` when available) so reviewers
    can inspect speech/drum/piano false intros and dropped guitar sustains without
    risking automatic deletion of quiet genuine guitar or guitar under speech.
    """
    g_ch = _as_channels_first(guitar_audio) if guitar_audio is not None else None
    b_ch = _as_channels_first(bass_audio) if bass_audio is not None else None
    m_ch = _as_channels_first(mix_audio) if mix_audio is not None else None
    d_ch = _as_channels_first(drums_audio) if drums_audio is not None else None
    v_ch = _as_channels_first(vocals_audio) if vocals_audio is not None else None
    p_ch = _as_channels_first(piano_audio) if piano_audio is not None else None
    o_ch = _as_channels_first(other_audio) if other_audio is not None else None

    if g_ch is None or g_ch.size == 0 or duration <= 0.0:
        return {
            "status": "unavailable",
            "auto_edits_applied": False,
            "false_intro_flag_count": 0,
            "false_intro_flags": [],
            "sustained_gap_count": 0,
            "sustained_coverage_gaps": [],
        }

    ordered = sorted(notes, key=note_time)
    false_intro_flags: list[dict[str, Any]] = []
    scan_limit = min(float(duration), float(intro_horizon_sec))

    for n in ordered:
        t0 = note_time(n)
        is_build = str(n.get("layer") or "").startswith("loop_build")
        if t0 > scan_limit and not is_build:
            continue
        if str(n.get("layer") or "") == "vocal_to_guitar":
            continue
        dur_n = max(0.08, min(note_dur(n) or 0.12, 0.30))
        s_idx = note_string(n)
        f_idx = note_fret(n)
        midi_val = int(
            n.get("midi", n.get("expectedMidi", int(open_midi[s_idx]) + f_idx))
        )

        g_seg = _slice_audio(g_ch, sample_rate, t0, t0 + dur_n)
        g_note_db = _note_band_db(g_seg, sample_rate, midi_val)
        g_rms, _, g_comb = _harmonic_comb_metrics(g_seg, sample_rate)
        b_note_db = _note_band_db(
            _slice_audio(b_ch, sample_rate, t0, t0 + dur_n), sample_rate, midi_val
        )
        m_slice = _slice_audio(m_ch, sample_rate, t0, t0 + dur_n)
        d_slice = _slice_audio(d_ch, sample_rate, t0, t0 + dur_n)
        v_slice = _slice_audio(v_ch, sample_rate, t0, t0 + dur_n)
        m_rms = _stereo_rms_db(m_slice) if m_slice is not None else -120.0
        d_rms = _stereo_rms_db(d_slice) if d_slice is not None else -120.0
        v_rms = _stereo_rms_db(v_slice) if v_slice is not None else -120.0
        p_note_db = _note_band_db(
            _slice_audio(p_ch, sample_rate, t0, t0 + dur_n), sample_rate, midi_val
        )
        o_note_db = _note_band_db(
            _slice_audio(o_ch, sample_rate, t0, t0 + dur_n), sample_rate, midi_val
        )

        # Preserve genuine quiet guitar & guitar under speech when guitar stem has harmonic support
        if g_rms >= -72.0 and (g_note_db >= -68.0 or g_comb >= 7.5):
            if p_note_db - g_note_db < 18.0:
                continue
        # Preserve genuine misrouted guitar loop in Other when drums/piano/vocals don't explain it
        if (
            g_rms < -76.0
            and o_note_db >= -52.0
            and max(d_rms, v_rms, p_note_db) - o_note_db <= 6.0
        ):
            continue

        likely_source = "near_silent_guitar"
        if p_note_db >= -55.0 and p_note_db - g_note_db >= 18.0:
            likely_source = "piano_stem"
        elif d_rms >= -55.0 and d_rms - g_rms >= 18.0:
            likely_source = "drum_only_passage"
        elif v_rms >= -55.0 and v_rms - g_rms >= 18.0:
            likely_source = "speech_or_vocal_only"
        elif b_note_db >= -55.0 and b_note_db - g_note_db >= 15.0:
            likely_source = "bass_stem"
        elif g_rms >= -74.0:
            continue

        false_intro_flags.append(
            {
                "time": round(t0, 4),
                "midi": midi_val,
                "layer": n.get("layer"),
                "likely_source": likely_source,
                "guitar_rms_db": round(g_rms, 2),
                "guitar_note_db": round(g_note_db, 2),
                "bass_note_db": round(b_note_db, 2),
                "mix_rms_db": round(m_rms, 2),
                "drums_rms_db": round(d_rms, 2),
                "vocals_rms_db": round(v_rms, 2),
                "piano_note_db": round(p_note_db, 2),
            }
        )

    # Part 2: Sustained-pitch coverage check across guitar vs bass vs mix
    sustained_gaps: list[dict[str, Any]] = []
    target_sr = 22050
    hop_length = 512
    hop_sec = float(hop_length) / float(target_sr)
    fmin_midi = max(36, int(min(open_midi)) - 2)
    n_bins = 48

    if g_ch.shape[1] >= int(0.5 * sample_rate):
        y_g = (
            librosa.resample(g_ch, orig_sr=sample_rate, target_sr=target_sr)
            if int(sample_rate) != target_sr
            else g_ch
        )
        cqt_g = np.sqrt(
            np.mean(
                np.square(
                    np.abs(
                        librosa.cqt(
                            y_g,
                            sr=target_sr,
                            hop_length=hop_length,
                            fmin=librosa.midi_to_hz(fmin_midi),
                            n_bins=n_bins,
                        )
                    ),
                    dtype=np.float64,
                ),
                axis=0,
            )
        )
        # Absolute dB (ref=1.0) so silent residue never looks like a strong sustain
        db_g = 20.0 * np.log10(np.maximum(cqt_g, 1e-6))

        db_b: np.ndarray | None = None
        if b_ch is not None and b_ch.shape[1] >= int(0.5 * sample_rate):
            y_b = (
                librosa.resample(b_ch, orig_sr=sample_rate, target_sr=target_sr)
                if int(sample_rate) != target_sr
                else b_ch
            )
            cqt_b = np.sqrt(
                np.mean(
                    np.square(
                        np.abs(
                            librosa.cqt(
                                y_b,
                                sr=target_sr,
                                hop_length=hop_length,
                                fmin=librosa.midi_to_hz(fmin_midi),
                                n_bins=n_bins,
                            )
                        ),
                        dtype=np.float64,
                    ),
                    axis=0,
                )
            )
            db_b = 20.0 * np.log10(np.maximum(cqt_b, 1e-6))

        db_m: np.ndarray | None = None
        if m_ch is not None and m_ch.shape[1] >= int(0.5 * sample_rate):
            y_m = (
                librosa.resample(m_ch, orig_sr=sample_rate, target_sr=target_sr)
                if int(sample_rate) != target_sr
                else m_ch
            )
            cqt_m = np.sqrt(
                np.mean(
                    np.square(
                        np.abs(
                            librosa.cqt(
                                y_m,
                                sr=target_sr,
                                hop_length=hop_length,
                                fmin=librosa.midi_to_hz(fmin_midi),
                                n_bins=n_bins,
                            )
                        ),
                        dtype=np.float64,
                    ),
                    axis=0,
                )
            )
            db_m = 20.0 * np.log10(np.maximum(cqt_m, 1e-6))

        frame_med = np.median(db_g, axis=0, keepdims=True)
        prominence = db_g - frame_med
        min_frames = max(4, int(round(0.45 / hop_sec)))

        chart_intervals: list[tuple[float, float, int]] = []
        for n in ordered:
            s_i = note_string(n)
            f_i = note_fret(n)
            m_i = int(n.get("midi", n.get("expectedMidi", int(open_midi[s_i]) + f_i)))
            t_i = note_time(n)
            d_i = max(0.04, note_dur(n) or 0.08)
            chart_intervals.append((t_i, t_i + d_i, m_i))

        for b_idx in range(n_bins):
            midi_p = fmin_midi + b_idx
            active = (db_g[b_idx] >= -46.0) & (prominence[b_idx] >= 11.0)
            # Suppress upper harmonic shadow when fundamental -12 or -19 semitones is >= as strong
            if b_idx >= 12:
                active = active & ~(db_g[b_idx - 12] >= db_g[b_idx] - 3.0)
            if b_idx >= 19:
                active = active & ~(db_g[b_idx - 19] >= db_g[b_idx] - 1.5)
            # Local spectral peak across adjacent semitones
            if b_idx > 0:
                active = active & (db_g[b_idx] >= db_g[b_idx - 1] - 0.5)
            if b_idx + 1 < n_bins:
                active = active & (db_g[b_idx] >= db_g[b_idx + 1] - 0.5)

            f_cur = 0
            n_f = db_g.shape[1]
            while f_cur < n_f:
                if not active[f_cur]:
                    f_cur += 1
                    continue
                f_end = f_cur + 1
                while f_end < n_f and active[f_end]:
                    f_end += 1
                if f_end - f_cur >= min_frames:
                    t_start = round(f_cur * hop_sec, 4)
                    t_end = round(min(duration, f_end * hop_sec), 4)
                    band_dur = t_end - t_start
                    g_band_db = float(np.median(db_g[b_idx, f_cur:f_end]))
                    b_band_db = (
                        float(np.median(db_b[b_idx, f_cur:f_end]))
                        if db_b is not None and f_end <= db_b.shape[1]
                        else -120.0
                    )
                    m_band_db = (
                        float(np.median(db_m[b_idx, f_cur:f_end]))
                        if db_m is not None and f_end <= db_m.shape[1]
                        else g_band_db
                    )
                    # Skip bass-dominated bands (Bass stem stronger than Guitar stem)
                    if b_band_db > g_band_db + 3.0:
                        f_cur = f_end
                        continue

                    covered_exact = 0.0
                    covered_octave = 0.0
                    for ns, ne, nm in chart_intervals:
                        ov = max(0.0, min(t_end, ne + 0.03) - max(t_start, ns - 0.03))
                        if ov <= 0.0:
                            continue
                        if nm == midi_p:
                            covered_exact += ov
                        elif (nm - midi_p) % 12 == 0:
                            covered_octave += ov

                    cov_ratio = min(1.0, covered_exact / max(band_dur, 1e-6))
                    if covered_exact < 0.05 and covered_octave < 0.15 * band_dur:
                        sustained_gaps.append(
                            {
                                "kind": "uncovered_sustained_pitch",
                                "start_sec": t_start,
                                "end_sec": t_end,
                                "duration_sec": round(band_dur, 4),
                                "midi": midi_p,
                                "covered_sec": round(covered_exact, 4),
                                "coverage_ratio": round(cov_ratio, 3),
                                "guitar_band_db": round(g_band_db, 2),
                                "bass_band_db": round(b_band_db, 2),
                                "mix_band_db": round(m_band_db, 2),
                            }
                        )
                    elif 0.0 < cov_ratio < 0.30 and band_dur - covered_exact >= 0.35:
                        sustained_gaps.append(
                            {
                                "kind": "truncated_sustain",
                                "start_sec": t_start,
                                "end_sec": t_end,
                                "duration_sec": round(band_dur, 4),
                                "midi": midi_p,
                                "covered_sec": round(covered_exact, 4),
                                "coverage_ratio": round(cov_ratio, 3),
                                "guitar_band_db": round(g_band_db, 2),
                                "bass_band_db": round(b_band_db, 2),
                                "mix_band_db": round(m_band_db, 2),
                            }
                        )
                f_cur = f_end

    sustained_gaps.sort(key=lambda item: (float(item["start_sec"]), int(item["midi"])))
    return {
        "status": "screened",
        "auto_edits_applied": False,
        "false_intro_flag_count": len(false_intro_flags),
        "false_intro_flags": false_intro_flags[:50],
        "sustained_gap_count": len(sustained_gaps),
        "sustained_coverage_gaps": sustained_gaps[:50],
    }


def recover_truncated_note_sustains(
    notes: list[dict[str, Any]],
    guitar_audio: np.ndarray | None,
    sample_rate: int,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    max_short_dur_sec: float = 0.28,
    min_extension_sec: float = 0.18,
    max_extend_sec: float = 2.50,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extend staccato-truncated notes when their exact CQT pitch continues ringing cleanly.

    Guards against false extensions by:
    - skipping palm-muted, harmonic, or slide-origin notes,
    - stopping on a >= +3.5 dB re-attack spike in the same semitone bin,
    - clamping strictly 15 ms before the next onset on the same string, and
    - clamping 25 ms before any cross-string onset more than 4 frets away so
      sustain-aware fretboard hand-span playability never degrades.
    """
    if not notes or guitar_audio is None or guitar_audio.size == 0 or sample_rate <= 0:
        return [dict(n) for n in notes], {"extended_count": 0, "added_sustain_sec": 0.0}

    g_ch = _as_channels_first(guitar_audio)
    if g_ch.shape[1] < int(0.5 * sample_rate):
        return [dict(n) for n in notes], {"extended_count": 0, "added_sustain_sec": 0.0}

    target_sr = 22050
    hop_length = 512
    hop_sec = float(hop_length) / float(target_sr)
    fmin_midi = max(36, int(min(open_midi)) - 2)
    n_bins = 48
    duration = float(g_ch.shape[1]) / float(sample_rate)

    y_g = (
        librosa.resample(g_ch, orig_sr=sample_rate, target_sr=target_sr)
        if int(sample_rate) != target_sr
        else g_ch
    )
    cqt_g = np.sqrt(
        np.mean(
            np.square(
                np.abs(
                    librosa.cqt(
                        y_g,
                        sr=target_sr,
                        hop_length=hop_length,
                        fmin=librosa.midi_to_hz(fmin_midi),
                        n_bins=n_bins,
                    )
                ),
                dtype=np.float64,
            ),
            axis=0,
        )
    )
    db_g = 20.0 * np.log10(np.maximum(cqt_g, 1e-6))
    frame_med = np.median(db_g, axis=0, keepdims=True)
    prominence = db_g - frame_med
    n_frames = db_g.shape[1]

    ordered = [
        dict(n) for n in sorted(notes, key=lambda x: (note_time(x), note_string(x)))
    ]
    n_notes = len(ordered)
    extended_count = 0
    added_sec = 0.0

    for i, note in enumerate(ordered):
        t0 = note_time(note)
        d0 = max(0.04, note_dur(note) or 0.08)
        if d0 > max_short_dur_sec:
            continue
        techs = set(note.get("techniques") or [])
        if (
            techs & {"palm_mute", "harmonic", "harmonic_pinch", "slide"}
            or note.get("slide_to_fret") is not None
        ):
            continue
        if note.get("bend_points") or note.get("bnv"):
            continue

        s_i = note_string(note)
        f_i = note_fret(note)
        midi_p = int(
            note.get("midi", note.get("expectedMidi", int(open_midi[s_i]) + f_i))
        )
        b_idx = midi_p - fmin_midi
        if b_idx < 0 or b_idx >= n_bins:
            continue

        # Upper bound from subsequent notes (same-string reattack or >4-fret hand shift)
        hard_end = min(duration, t0 + max_extend_sec)
        for j in range(i + 1, n_notes):
            tj = note_time(ordered[j])
            if tj >= hard_end:
                break
            if tj <= t0 + 0.02:
                continue
            sj = note_string(ordered[j])
            fj = note_fret(ordered[j])
            if sj == s_i:
                hard_end = min(hard_end, tj - 0.015)
                break
            if f_i > 0 and fj > 0 and abs(fj - f_i) > 4:
                hard_end = min(hard_end, tj - 0.025)

        if hard_end - (t0 + d0) < min_extension_sec:
            continue

        f_start = max(0, min(n_frames - 1, int(round(t0 / hop_sec))))
        f_limit = max(f_start + 1, min(n_frames, int(round(hard_end / hop_sec))))
        attack_db = float(np.max(db_g[b_idx, f_start : min(n_frames, f_start + 3)]))
        if attack_db < -42.0:
            continue

        prev_db = attack_db
        f_last_ring = f_start
        gap_frames = 0
        for f_cur in range(f_start + 1, f_limit):
            cur_db = float(db_g[b_idx, f_cur])
            cur_prom = float(prominence[b_idx, f_cur])
            # Stop on genuine re-attack spike after initial 70ms transient settles
            if f_cur >= f_start + 3 and cur_db - prev_db >= 3.5:
                break
            prev_db = min(prev_db, cur_db) if cur_db < prev_db else cur_db
            is_ringing = cur_db >= max(-45.0, attack_db - 18.0) and cur_prom >= 10.5
            if (
                is_ringing
                and b_idx >= 12
                and float(db_g[b_idx - 12, f_cur]) >= cur_db - 2.5
            ):
                is_ringing = False
            if (
                is_ringing
                and b_idx > 0
                and cur_db < float(db_g[b_idx - 1, f_cur]) - 1.0
            ):
                is_ringing = False
            if (
                is_ringing
                and b_idx + 1 < n_bins
                and cur_db < float(db_g[b_idx + 1, f_cur]) - 1.0
            ):
                is_ringing = False

            if is_ringing:
                f_last_ring = f_cur
                gap_frames = 0
            else:
                gap_frames += 1
                if gap_frames >= 2:
                    break

        cand_dur = round(min(hard_end - t0, (f_last_ring + 1) * hop_sec - t0), 4)
        if cand_dur - d0 >= min_extension_sec:
            note["d"] = cand_dur
            for alias in ("dur", "sus", "duration", "sustain", "duration_seconds"):
                if alias in note:
                    note[alias] = cand_dur
            extended_count += 1
            added_sec += cand_dur - d0

    return ordered, {
        "extended_count": extended_count,
        "added_sustain_sec": round(added_sec, 3),
    }
