"""Gated 17-piece drum highway (``drum_tab.json``) and piano/keys arrangement builders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt
import soundfile as sf

from src.ml.guitar_acoustics import phase_safe_stereo_to_mono

GM_MIDI_TO_DRUM_PIECE: dict[int, str] = {
    35: "kick",
    36: "kick",
    37: "snare_xstick",
    38: "snare",
    40: "snare",
    41: "tom_floor",
    42: "hh_closed",
    43: "tom_low",
    44: "hh_pedal",
    45: "tom_mid",
    46: "hh_open",
    47: "tom_mid",
    48: "tom_hi",
    49: "crash_l",
    50: "tom_hi",
    51: "ride",
    52: "china",
    53: "ride_bell",
    55: "splash",
    57: "crash_r",
    59: "ride",
    30: "stack",
    80: "bell",
}

_PIECE_LABELS: dict[str, str] = {
    "kick": "Kick",
    "snare": "Snare",
    "snare_xstick": "Cross-Stick",
    "hh_closed": "Hi-Hat Closed",
    "hh_open": "Hi-Hat Open",
    "hh_pedal": "Hi-Hat Pedal",
    "tom_hi": "High Tom",
    "tom_mid": "Mid Tom",
    "tom_low": "Low Tom",
    "tom_floor": "Floor Tom",
    "crash_l": "Crash Left",
    "crash_r": "Crash Right",
    "ride": "Ride",
    "ride_bell": "Ride Bell",
    "splash": "Splash",
    "china": "China",
    "stack": "Stack",
    "bell": "Bell",
}


def _rms_dbfs(audio: np.ndarray) -> float:
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return 20.0 * float(np.log10(max(rms, 1e-6)))


def _bandpass_onsets(
    mono: np.ndarray,
    sr: int,
    low_hz: float | None,
    high_hz: float | None,
    *,
    delta: float = 0.14,
    wait_sec: float = 0.065,
) -> list[tuple[float, int]]:
    nyq = 0.5 * sr
    if low_hz is not None and high_hz is not None:
        sos = butter(
            4,
            [max(20.0, low_hz) / nyq, min(nyq * 0.96, high_hz) / nyq],
            btype="bandpass",
            output="sos",
        )
    elif high_hz is not None:
        sos = butter(4, min(nyq * 0.96, high_hz) / nyq, btype="lowpass", output="sos")
    elif low_hz is not None:
        sos = butter(4, max(20.0, low_hz) / nyq, btype="highpass", output="sos")
    else:
        return []

    filtered = sosfiltfilt(sos, mono.astype(np.float64)).astype(np.float32)
    band_db = _rms_dbfs(filtered)
    if band_db < -52.0:
        return []
    hop = 256
    oenv = librosa.onset.onset_strength(y=filtered, sr=sr, hop_length=hop)
    if oenv.size == 0 or float(np.max(oenv)) <= 1e-6:
        return []
    oenv_norm = oenv / float(np.max(oenv))
    wait_frames = max(1, int(round(wait_sec * sr / hop)))
    peaks = librosa.util.peak_pick(
        oenv_norm,
        pre_max=2,
        post_max=2,
        pre_avg=4,
        post_avg=4,
        delta=delta,
        wait=wait_frames,
    )
    out: list[tuple[float, int]] = []
    for p in peaks:
        t_sec = round(float(p * hop) / float(sr), 3)
        vel = max(35, min(127, int(round(45 + 80 * float(oenv_norm[p])))))
        out.append((t_sec, vel))
    return out


def drum_stem_has_percussion(
    drums_audio: np.ndarray,
    mix_audio: np.ndarray | None,
    sample_rate: int,
    *,
    min_abs_dbfs: float = -24.0,
    min_rel_dbfs: float = -20.0,
    min_hits_per_sec: float = 1.0,
) -> tuple[bool, dict[str, Any]]:
    """Gate out empty or guitar-bleed-only drum stems."""
    d_mono = phase_safe_stereo_to_mono(drums_audio)
    d_db = _rms_dbfs(d_mono)
    m_db = (
        _rms_dbfs(phase_safe_stereo_to_mono(mix_audio))
        if mix_audio is not None
        else d_db
    )
    rel_db = d_db - m_db
    dur = max(1.0, len(d_mono) / float(sample_rate))

    oenv = librosa.onset.onset_strength(y=d_mono, sr=sample_rate, hop_length=512)
    peaks = (
        librosa.onset.onset_detect(
            onset_envelope=oenv, sr=sample_rate, hop_length=512, delta=0.18
        )
        if oenv.size
        else np.array([])
    )
    hits_per_sec = len(peaks) / dur
    passed = (
        d_db >= min_abs_dbfs
        and rel_db >= min_rel_dbfs
        and hits_per_sec >= min_hits_per_sec
    )
    return passed, {
        "drums_dbfs": round(d_db, 2),
        "mix_dbfs": round(m_db, 2),
        "rel_dbfs": round(rel_db, 2),
        "hits_per_sec": round(hits_per_sec, 3),
    }


def transcribe_feedback_drum_tab(
    drums_wav: Path | None,
    mix_wav: Path | None,
    duration: float,
    *,
    mode: str = "auto",
) -> dict[str, Any]:
    """Transcribe a gated FeedBack ``drum_tab.json`` payload from an isolated drums stem."""
    if mode == "off":
        return {"status": "off", "drum_tab": None, "metrics": {}}
    if drums_wav is None or not Path(drums_wav).is_file():
        return {"status": "missing_drums_stem", "drum_tab": None, "metrics": {}}

    d_audio, sr = sf.read(str(drums_wav), dtype="float32")
    m_audio = None
    if mix_wav is not None and Path(mix_wav).is_file():
        m_audio, _ = sf.read(str(mix_wav), dtype="float32")

    has_drums, metrics = drum_stem_has_percussion(d_audio, m_audio, int(sr))
    if not has_drums and mode == "auto":
        return {"status": "suppressed_no_drums", "drum_tab": None, "metrics": metrics}

    mono = phase_safe_stereo_to_mono(d_audio)
    raw_hits: list[dict[str, Any]] = []
    for piece, lo, hi, delta in (
        ("kick", None, 130.0, 0.16),
        ("snare", 180.0, 2200.0, 0.18),
        ("hh_closed", 5200.0, None, 0.15),
    ):
        for t_sec, vel in _bandpass_onsets(mono, int(sr), lo, hi, delta=delta):
            if 0.0 <= t_sec <= duration:
                raw_hits.append({"t": t_sec, "p": piece, "v": vel})

    raw_hits.sort(key=lambda h: (h["t"], h["p"]))
    deduped: list[dict[str, Any]] = []
    last_by_piece: dict[str, float] = {}
    for h in raw_hits:
        prev_t = last_by_piece.get(h["p"], -1.0)
        if h["t"] - prev_t < 0.022:
            continue
        last_by_piece[h["p"]] = h["t"]
        deduped.append(h)

    if len(deduped) < 8 and mode == "auto":
        return {
            "status": "suppressed_sparse_hits",
            "drum_tab": None,
            "metrics": {**metrics, "hits": len(deduped)},
        }

    used_pieces = sorted({h["p"] for h in deduped})
    kit = [
        {"id": pid, "name": _PIECE_LABELS.get(pid, pid.title())} for pid in used_pieces
    ]
    return {
        "status": "generated",
        "drum_tab": {"version": 1, "kit": kit, "hits": deduped},
        "metrics": {**metrics, "hits": len(deduped), "pieces": used_pieces},
    }


def piano_stem_has_keys(
    piano_audio: np.ndarray,
    mix_audio: np.ndarray | None,
    guitar_audio: np.ndarray | None,
    sample_rate: int,
    *,
    min_abs_dbfs: float = -36.0,
    min_rel_dbfs: float = -24.0,
    min_active_sec: float = 5.0,
) -> tuple[bool, dict[str, Any]]:
    """Gate out empty or guitar-bleed-only piano stems before emitting ``type: piano``."""
    p_mono = phase_safe_stereo_to_mono(piano_audio)
    p_db = _rms_dbfs(p_mono)
    m_db = (
        _rms_dbfs(phase_safe_stereo_to_mono(mix_audio))
        if mix_audio is not None
        else p_db
    )
    g_db = (
        _rms_dbfs(phase_safe_stereo_to_mono(guitar_audio))
        if guitar_audio is not None
        else -120.0
    )
    rel_db = p_db - m_db
    vs_guitar_db = p_db - g_db

    hop = max(256, int(sample_rate * 0.05))
    frame_len = hop * 2
    if len(p_mono) < frame_len:
        return False, {
            "piano_dbfs": round(p_db, 2),
            "rel_dbfs": round(rel_db, 2),
            "active_sec": 0.0,
        }
    rms_frames = librosa.feature.rms(y=p_mono, frame_length=frame_len, hop_length=hop)[
        0
    ]
    frame_db = 20.0 * np.log10(np.maximum(rms_frames, 1e-6))
    active_sec = int(np.sum(frame_db > max(-46.0, p_db - 14.0))) * (
        hop / float(sample_rate)
    )

    passed = (
        p_db >= min_abs_dbfs
        and rel_db >= min_rel_dbfs
        and vs_guitar_db >= -6.0
        and active_sec >= min_active_sec
    )
    return passed, {
        "piano_dbfs": round(p_db, 2),
        "mix_dbfs": round(m_db, 2),
        "rel_dbfs": round(rel_db, 2),
        "vs_guitar_db": round(vs_guitar_db, 2),
        "active_sec": round(active_sec, 2),
    }


def transcribe_feedback_piano_arrangement(
    piano_wav: Path | None,
    mix_wav: Path | None,
    guitar_wav: Path | None,
    beats: list[dict[str, Any]],
    sections: list[dict[str, Any]],
    duration: float,
    *,
    mode: str = "auto",
) -> dict[str, Any]:
    """Transcribe a gated FeedBack ``type: piano`` arrangement from an isolated piano stem."""
    if mode == "off":
        return {"status": "off", "arrangement": None, "metrics": {}}
    if piano_wav is None or not Path(piano_wav).is_file():
        return {"status": "missing_piano_stem", "arrangement": None, "metrics": {}}

    p_audio, sr = sf.read(str(piano_wav), dtype="float32")
    m_audio = (
        sf.read(str(mix_wav), dtype="float32")[0]
        if mix_wav and Path(mix_wav).is_file()
        else None
    )
    g_audio = (
        sf.read(str(guitar_wav), dtype="float32")[0]
        if guitar_wav and Path(guitar_wav).is_file()
        else None
    )

    has_keys, metrics = piano_stem_has_keys(p_audio, m_audio, g_audio, int(sr))
    if not has_keys and mode == "auto":
        return {
            "status": "suppressed_no_piano",
            "arrangement": None,
            "metrics": metrics,
        }

    mono = phase_safe_stereo_to_mono(p_audio).astype(np.float32)
    target_sr = 22050
    if int(sr) != target_sr and mono.size > 0:
        mono = librosa.resample(mono, orig_sr=int(sr), target_sr=target_sr)
    hop = 512
    cqt = np.abs(
        librosa.cqt(
            mono,
            sr=target_sr,
            hop_length=hop,
            fmin=float(librosa.midi_to_hz(36)),
            n_bins=60,
            bins_per_octave=12,
        )
    )
    cqt_db = librosa.amplitude_to_db(cqt, ref=float(np.max(cqt)) if cqt.size else 1.0)
    hop_sec = hop / float(target_sr)

    notes: list[dict[str, Any]] = []
    active_thresh = -22.0
    n_bins, n_frames = cqt_db.shape
    for b in range(n_bins):
        midi_pitch = 36 + b
        row = cqt_db[b]
        idx = 0
        while idx < n_frames:
            if row[idx] < active_thresh:
                idx += 1
                continue
            start_i = idx
            while idx < n_frames and row[idx] >= active_thresh - 4.0:
                idx += 1
            dur_s = (idx - start_i) * hop_sec
            t_s = start_i * hop_sec
            if dur_s >= 0.10 and t_s + dur_s <= duration:
                peak_db = float(np.max(row[start_i:idx]))
                local_max = True
                if b > 0 and float(np.max(cqt_db[b - 1, start_i:idx])) > peak_db + 1.5:
                    local_max = False
                if (
                    b + 1 < n_bins
                    and float(np.max(cqt_db[b + 1, start_i:idx])) > peak_db + 1.5
                ):
                    local_max = False
                if local_max:
                    notes.append(
                        {
                            "time": round(t_s, 4),
                            "duration": round(min(dur_s, duration - t_s), 4),
                            "pitch": midi_pitch,
                        }
                    )

    notes.sort(key=lambda n: (n["time"], n["pitch"]))
    if len(notes) < 8 and mode == "auto":
        return {
            "status": "suppressed_sparse_notes",
            "arrangement": None,
            "metrics": {**metrics, "notes": len(notes)},
        }

    return {
        "status": "generated",
        "arrangement": {
            "name": "Keys",
            "notes": notes,
            "beats": beats,
            "sections": sections,
        },
        "metrics": {**metrics, "notes": len(notes)},
    }
