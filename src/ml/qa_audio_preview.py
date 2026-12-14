"""Audio slice encoding and Karplus-Strong/timbre tab preview synthesis."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any
import wave

import librosa
import numpy as np

from src.ml.lead_tab_refiner import STANDARD_OPEN_MIDI


def _pcm16_wav_b64(mono: np.ndarray, sr: int) -> str:
    """Peak-normalize a mono float array and encode as base64 PCM16 WAV."""
    arr = np.asarray(mono, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1e-6:
        arr = (arr / peak) * 0.88
    pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_wav_slice_b64(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    *,
    origin_sec: float = 0.0,
    target_sr: int = 16000,
) -> str:
    """Slice a window from guitar audio and return base64 16 kHz mono WAV."""
    if audio.size == 0 or end_sec <= start_sec:
        return _pcm16_wav_b64(np.zeros(target_sr // 4, dtype=np.float32), target_sr)
    from src.ml.guitar_acoustics import phase_safe_stereo_to_mono

    mono = phase_safe_stereo_to_mono(audio)

    i0 = max(0, int(round((start_sec - origin_sec) * sample_rate)))
    i1 = min(len(mono), int(round((end_sec - origin_sec) * sample_rate)))
    seg = mono[i0:i1]
    if seg.size < 128:
        seg = np.zeros(
            max(128, int((end_sec - start_sec) * sample_rate)), dtype=np.float32
        )
    if int(sample_rate) != int(target_sr):
        seg = librosa.resample(seg, orig_sr=int(sample_rate), target_sr=int(target_sr))
    return _pcm16_wav_b64(seg, target_sr)


def synthesize_tab_preview_wav_b64(
    window_notes: list[dict[str, Any]],
    start_sec: float,
    end_sec: float,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    sample_rate: int = 16000,
) -> str:
    """Synthesize a clean plucked-guitar audio preview of candidate tab notes."""
    dur_total = max(0.5, float(end_sec - start_sec))
    n_samples = int(round(dur_total * sample_rate))
    buf = np.zeros(n_samples, dtype=np.float32)

    for n in window_notes:
        t_rel = float(n.get("t", n.get("time", start_sec))) - start_sec
        d_val = max(0.06, min(2.0, float(n.get("d", n.get("sus", 0.2)))))
        if t_rel < -0.05 or t_rel >= dur_total:
            continue
        s = int(n.get("string", n.get("s", 0)))
        f = int(n.get("fret", n.get("f", 0)))
        midi = int(n.get("midi", n.get("expectedMidi", open_midi[s] + f)))
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        i0 = max(0, int(round(t_rel * sample_rate)))
        i1 = min(n_samples, int(round((t_rel + d_val) * sample_rate)))
        if i1 <= i0:
            continue
        t_vec = np.arange(i1 - i0, dtype=np.float32) / float(sample_rate)
        env = np.minimum(1.0, t_vec / 0.006) * np.exp(-3.2 * t_vec)
        tone = (
            0.55 * np.sin(2.0 * np.pi * f0 * t_vec)
            + 0.28 * np.sin(2.0 * np.pi * 2.0 * f0 * t_vec)
            + 0.12 * np.sin(2.0 * np.pi * 3.0 * f0 * t_vec)
        )
        buf[i0:i1] += (0.28 * env * tone).astype(np.float32)
    return _pcm16_wav_b64(buf, sample_rate)


def synthesize_voicing_timbre_wav_b64(
    window_notes: list[dict[str, Any]],
    start_sec: float,
    end_sec: float,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    sample_rate: int = 16000,
    save_path: Path | None = None,
) -> str:
    """Synthesize a physically modeled string-timbre guitar preview for A/B voicing audition.

    Models vibrating string length (2^(-fret/12)), wound vs. plain steel string stiffness
    inharmonicity, open-string metallic sustain vs. warm high-fret overtone damping, and
    adjacent low-string power-chord body warmth so Audio+Vision models can compare timbre.
    """
    dur_total = max(0.5, float(end_sec - start_sec))
    n_samples = int(round(dur_total * sample_rate))
    buf = np.zeros(n_samples, dtype=np.float32)

    base_stiffness = (3.2e-4, 2.2e-4, 1.4e-4, 0.9e-4, 0.6e-4, 0.4e-4)
    times_all = [float(n.get("t", n.get("time", start_sec))) for n in window_notes]
    strings_all = [int(n.get("string", n.get("s", 0))) for n in window_notes]

    for idx, n in enumerate(window_notes):
        t_abs = times_all[idx]
        t_rel = t_abs - start_sec
        d_val = max(0.08, min(2.2, float(n.get("d", n.get("sus", 0.25)))))
        if t_rel < -0.05 or t_rel >= dur_total:
            continue
        s = max(0, min(5, strings_all[idx]))
        f = max(0, min(24, int(n.get("fret", n.get("f", 0)))))
        midi = int(n.get("midi", n.get("expectedMidi", open_midi[s] + f)))
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))

        i0 = max(0, int(round(t_rel * sample_rate)))
        tail_bonus = 0.28 if f == 0 else max(0.05, 0.16 - 0.006 * f)
        i1 = min(n_samples, int(round((t_rel + d_val + tail_bonus) * sample_rate)))
        if i1 <= i0:
            continue
        t_vec = np.arange(i1 - i0, dtype=np.float32) / float(sample_rate)

        length_ratio = 2.0 ** (-f / 12.0)
        b_eff = base_stiffness[s] / max(0.22, length_ratio * length_ratio)

        if f == 0:
            atk_sec = 0.003
            base_decay = 1.45 + 0.12 * (5 - s)
            rolloff_exp = 0.85
            hf_damp = 0.14
            amp_scale = 0.30
        else:
            atk_sec = 0.0045 + 0.0003 * f
            base_decay = 2.15 + 0.11 * f + 0.08 * (5 - s)
            rolloff_exp = 1.12 + 0.075 * f + 0.13 * (5 - s)
            hf_damp = 0.26 + 0.015 * f
            amp_scale = 0.27

        attack_env = np.minimum(1.0, t_vec / atk_sec)
        note_sig = np.zeros_like(t_vec)
        nyquist_guard = 0.45 * float(sample_rate)

        for k in range(1, 7):
            fk = f0 * float(k) * float(np.sqrt(1.0 + b_eff * (k * k)))
            if fk >= nyquist_guard:
                break
            harm_amp = float(k) ** (-rolloff_exp)
            if f >= 5 and s <= 2 and k in (1, 2):
                harm_amp *= 1.18
            if f == 0 and k >= 3:
                harm_amp *= 1.25
            harm_decay = np.exp(-base_decay * (1.0 + hf_damp * (k - 1)) * t_vec)
            note_sig += (
                harm_amp * harm_decay * np.sin(2.0 * np.pi * fk * t_vec)
            ).astype(np.float32)

        is_low_power_chord = s <= 2 and any(
            j != idx and strings_all[j] <= 2 and abs(times_all[j] - t_abs) <= 0.04
            for j in range(len(window_notes))
        )
        if is_low_power_chord:
            note_sig = np.tanh(1.35 * note_sig) / 1.15

        buf[i0:i1] += (amp_scale * attack_env * note_sig).astype(np.float32)

    peak = float(np.max(np.abs(buf))) if buf.size else 0.0
    if peak > 0.85:
        buf = (buf * (0.85 / peak)).astype(np.float32)

    b64_data = _pcm16_wav_b64(buf, sample_rate)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(base64.b64decode(b64_data))
    return b64_data
