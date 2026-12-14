"""Gated pitched vocal karaoke sidecars (``lyrics.json`` + ``vocal_pitch.json``) for FeedBack."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from src.ml.guitar_acoustics import phase_safe_stereo_to_mono

_LRC_TIME_RE = re.compile(r"\[(\d{1,2}):(\d{2}(?:\.\d{1,3})?)\]")
_HALLUCINATION_STRINGS = {
    "thank you for watching",
    "thanks for watching",
    "subscribe",
    "like and subscribe",
    "music",
    "[music]",
    "(music)",
    "applause",
    "[applause]",
    "you",
    ".",
}


def _rms_dbfs(audio: np.ndarray) -> float:
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return 20.0 * float(np.log10(max(rms, 1e-6)))


def vocal_stem_has_singing(
    vocals_audio: np.ndarray,
    mix_audio: np.ndarray | None,
    sample_rate: int,
    *,
    min_abs_dbfs: float = -45.0,
    min_rel_dbfs: float = -26.0,
    min_active_sec: float = 4.0,
) -> tuple[bool, dict[str, Any]]:
    """Gate out empty or bleed-only vocal stems before karaoke extraction."""
    v_mono = phase_safe_stereo_to_mono(vocals_audio)
    v_db = _rms_dbfs(v_mono)
    m_db = (
        _rms_dbfs(phase_safe_stereo_to_mono(mix_audio))
        if mix_audio is not None
        else v_db
    )
    rel_db = v_db - m_db

    hop = max(256, int(sample_rate * 0.05))
    frame_len = hop * 2
    if len(v_mono) < frame_len:
        return False, {
            "vocals_dbfs": round(v_db, 2),
            "rel_dbfs": round(rel_db, 2),
            "active_sec": 0.0,
        }

    rms_frames = librosa.feature.rms(y=v_mono, frame_length=frame_len, hop_length=hop)[
        0
    ]
    frame_db = 20.0 * np.log10(np.maximum(rms_frames, 1e-6))
    active_frames = int(np.sum(frame_db > max(-48.0, v_db - 14.0)))
    active_sec = active_frames * (hop / float(sample_rate))

    passed = (
        v_db >= min_abs_dbfs and rel_db >= min_rel_dbfs and active_sec >= min_active_sec
    )
    return passed, {
        "vocals_dbfs": round(v_db, 2),
        "mix_dbfs": round(m_db, 2),
        "rel_dbfs": round(rel_db, 2),
        "active_sec": round(active_sec, 2),
    }


def parse_lrc_lyrics(
    lrc_text: str,
    duration: float,
) -> list[dict[str, Any]]:
    """Parse ``.lrc`` timestamps into FeedBack word-level ``lyrics.json`` entries."""
    raw_lines: list[tuple[float, str]] = []
    for line in lrc_text.splitlines():
        matches = list(_LRC_TIME_RE.finditer(line))
        if not matches:
            continue
        text = _LRC_TIME_RE.sub("", line).strip()
        if not text or text.lower() in _HALLUCINATION_STRINGS:
            continue
        for m in matches:
            t_sec = int(m.group(1)) * 60.0 + float(m.group(2))
            if 0.0 <= t_sec < duration:
                raw_lines.append((t_sec, text))

    raw_lines.sort(key=lambda item: item[0])
    tokens: list[dict[str, Any]] = []
    for idx, (start_t, text) in enumerate(raw_lines):
        next_t = (
            raw_lines[idx + 1][0]
            if idx + 1 < len(raw_lines)
            else min(duration, start_t + 4.0)
        )
        line_dur = max(0.25, min(next_t - start_t, 8.0))
        words = [w for w in text.split() if w]
        if not words:
            continue
        step = line_dur / float(len(words))
        for w_idx, word in enumerate(words):
            wt = round(start_t + w_idx * step, 3)
            wd = round(min(step * 0.92, max(0.05, duration - wt)), 3)
            if wt + wd <= duration + 0.01 and wd > 0.0:
                tokens.append({"t": wt, "d": wd, "w": word})
    return tokens


def _estimate_f0_yin_numpy(
    y: np.ndarray,
    sr: int,
    fmin: float = 65.41,
    fmax: float = 1046.5,
    frame_length: int = 1024,
    hop_length: int = 256,
    threshold: float = 0.25,
) -> np.ndarray:
    """Pure-NumPy YIN pitch estimator (avoids Windows Numba gufunc crashes)."""
    pad = frame_length // 2
    y_pad = np.pad(y.astype(np.float64), (pad, pad), mode="constant")
    n_frames = 1 + max(0, (y_pad.size - frame_length) // hop_length)
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32)

    min_lag = max(2, int(np.floor(sr / fmax)))
    max_lag = min(frame_length // 2, int(np.ceil(sr / fmin)))
    if max_lag <= min_lag + 2:
        return np.zeros(n_frames, dtype=np.float32)

    n_fft = 1 << (2 * frame_length - 1).bit_length()
    stride = y_pad.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        y_pad,
        shape=(n_frames, frame_length),
        strides=(hop_length * stride, stride),
    )

    f0_out = np.zeros(n_frames, dtype=np.float32)
    half_n = frame_length // 2
    batch_size = 512
    for start in range(0, n_frames, batch_size):
        batch = frames[start : start + batch_size]
        x = batch[:, :half_n]
        e0 = np.sum(x * x, axis=1, keepdims=True)
        cs = np.concatenate(
            [
                np.zeros((batch.shape[0], 1), dtype=np.float64),
                np.cumsum(batch * batch, axis=1),
            ],
            axis=1,
        )
        e_lag = cs[:, half_n : half_n + max_lag + 1] - cs[:, : max_lag + 1]

        spec_x = np.fft.rfft(x, n=n_fft, axis=1)
        spec_b = np.fft.rfft(batch, n=n_fft, axis=1)
        acf = np.fft.irfft(np.conj(spec_x) * spec_b, n=n_fft, axis=1)[:, : max_lag + 1]

        diff = np.maximum(e0 + e_lag - 2.0 * acf, 0.0)
        cmndf = np.ones_like(diff)
        cumsum_d = np.cumsum(diff[:, 1:], axis=1)
        lags = np.arange(1, max_lag + 1, dtype=np.float64)[None, :]
        denom = np.where(cumsum_d > 1e-12, cumsum_d, 1.0)
        cmndf[:, 1:] = np.where(cumsum_d > 1e-12, diff[:, 1:] * lags / denom, 1.0)

        for idx in range(batch.shape[0]):
            curve = cmndf[idx, min_lag : max_lag + 1]
            below = np.flatnonzero(curve < threshold)
            if below.size > 0:
                rel = int(below[0])
                while rel + 1 < curve.size and curve[rel + 1] < curve[rel]:
                    rel += 1
            else:
                rel = int(np.argmin(curve))
                if curve[rel] > 0.45:
                    continue
            lag = float(min_lag + rel)
            if 0 < rel < curve.size - 1:
                y0, y1, y2 = curve[rel - 1], curve[rel], curve[rel + 1]
                d_par = y0 - 2.0 * y1 + y2
                if abs(d_par) > 1e-12:
                    lag += float(np.clip(0.5 * (y0 - y2) / d_par, -0.5, 0.5))
            if lag > 0:
                f0_out[start + idx] = float(sr / lag)
    return f0_out


def extract_vocal_pitch_payload(
    vocals_audio: np.ndarray,
    sample_rate: int,
    lyrics: list[dict[str, Any]] | None,
    duration: float,
) -> dict[str, Any]:
    """Extract per-token or voiced-phrase vocal MIDI pitches for ``vocal_pitch.json``."""
    v_mono = phase_safe_stereo_to_mono(vocals_audio).astype(np.float32)
    target_sr = 16000
    if sample_rate != target_sr and v_mono.size > 0:
        v_mono = librosa.resample(v_mono, orig_sr=sample_rate, target_sr=target_sr)
    sr = target_sr
    hop = 256
    if v_mono.size < hop * 4:
        return {"version": 1, "notes": []}

    f0 = _estimate_f0_yin_numpy(
        v_mono,
        sr=sr,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C6")),
        frame_length=1024,
        hop_length=hop,
    )
    rms = librosa.feature.rms(y=v_mono, frame_length=1024, hop_length=hop)[0]
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))
    peak_db = float(np.percentile(rms_db, 95)) if rms_db.size else -80.0
    voiced = (
        (rms_db >= max(-45.0, peak_db - 22.0))
        & np.isfinite(f0)
        & (f0 >= 65.0)
        & (f0 <= 1050.0)
    )
    midi_frames = np.where(
        voiced, np.round(librosa.hz_to_midi(np.maximum(f0, 1.0))), -1
    ).astype(np.int32)
    hop_sec = hop / float(sr)

    notes: list[dict[str, Any]] = []
    if lyrics:
        for tok in lyrics:
            t0 = float(tok["t"])
            d0 = max(0.05, float(tok["d"]))
            i0 = max(0, int(round(t0 / hop_sec)))
            i1 = min(len(midi_frames), max(i0 + 1, int(round((t0 + d0) / hop_sec))))
            seg = midi_frames[i0:i1]
            valid = seg[seg >= 0]
            if valid.size == 0:
                continue
            med_midi = int(round(float(np.median(valid))))
            if 0 <= med_midi <= 127 and t0 + d0 <= duration + 0.05:
                notes.append({"t": round(t0, 3), "d": round(d0, 3), "midi": med_midi})
    else:
        idx = 0
        n_frames = len(midi_frames)
        while idx < n_frames:
            if midi_frames[idx] < 0:
                idx += 1
                continue
            start_i = idx
            cur_m = int(midi_frames[idx])
            while (
                idx < n_frames
                and midi_frames[idx] >= 0
                and abs(int(midi_frames[idx]) - cur_m) <= 1
            ):
                idx += 1
            dur_s = (idx - start_i) * hop_sec
            t_s = start_i * hop_sec
            if dur_s >= 0.10 and t_s + dur_s <= duration + 0.05:
                med_midi = int(round(float(np.median(midi_frames[start_i:idx]))))
                if 36 <= med_midi <= 88:
                    notes.append(
                        {
                            "t": round(t_s, 3),
                            "d": round(min(dur_s, duration - t_s), 3),
                            "midi": med_midi,
                        }
                    )
    return {"version": 1, "notes": notes}


def build_feedback_karaoke_sidecars(
    vocals_wav: Path | None,
    mix_wav: Path | None,
    duration: float,
    *,
    lrc_path: Path | None = None,
    mode: str = "auto",
) -> dict[str, Any]:
    """Build gated ``lyrics.json`` and ``vocal_pitch.json`` sidecars for FeedBack."""
    if mode == "off":
        return {
            "status": "off",
            "lyrics": None,
            "lyrics_source": None,
            "vocal_pitch": None,
            "metrics": {},
        }
    if vocals_wav is None or not Path(vocals_wav).is_file():
        return {
            "status": "missing_vocals_stem",
            "lyrics": None,
            "lyrics_source": None,
            "vocal_pitch": None,
            "metrics": {},
        }

    v_audio, sr = sf.read(str(vocals_wav), dtype="float32")
    m_audio = None
    if mix_wav is not None and Path(mix_wav).is_file():
        m_audio, _ = sf.read(str(mix_wav), dtype="float32")

    has_singing, metrics = vocal_stem_has_singing(v_audio, m_audio, int(sr))
    lyrics: list[dict[str, Any]] | None = None
    lyrics_source: str | None = None

    if lrc_path is not None and Path(lrc_path).is_file():
        lyrics = parse_lrc_lyrics(Path(lrc_path).read_text(encoding="utf-8"), duration)
        lyrics_source = "authored" if lyrics else None
    elif not has_singing and mode == "auto":
        return {
            "status": "suppressed_no_singing",
            "lyrics": None,
            "lyrics_source": None,
            "vocal_pitch": None,
            "metrics": metrics,
        }

    vocal_pitch = extract_vocal_pitch_payload(v_audio, int(sr), lyrics, duration)
    if not vocal_pitch["notes"] and not lyrics:
        return {
            "status": "suppressed_empty_pitch",
            "lyrics": None,
            "lyrics_source": None,
            "vocal_pitch": None,
            "metrics": metrics,
        }
    return {
        "status": "generated",
        "lyrics": lyrics,
        "lyrics_source": lyrics_source,
        "vocal_pitch": vocal_pitch if vocal_pitch["notes"] else None,
        "metrics": {
            **metrics,
            "pitch_notes": len(vocal_pitch["notes"]),
            "lyric_tokens": len(lyrics or []),
        },
    }
