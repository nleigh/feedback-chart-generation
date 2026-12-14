"""Deterministic Karplus-Strong + drum-bleed + odd-meter synthetic regression bench."""

from __future__ import annotations

from typing import Any

import numpy as np


def _ks_pluck(
    f0: float,
    dur_sec: float,
    sr: int,
    rng: np.random.Generator,
    brightness: float = 0.45,
) -> np.ndarray:
    n = max(2, int(round(dur_sec * sr)))
    period = max(2, int(round(sr / max(20.0, f0))))
    buf = rng.uniform(-1.0, 1.0, period).astype(np.float64)
    for _ in range(int(3 * (1.0 - brightness)) + 1):
        buf = 0.5 * (buf + np.roll(buf, 1))
    out = np.empty(n, dtype=np.float64)
    decay = 0.996
    for i in range(n):
        j = i % period
        out[i] = buf[j]
        buf[j] = decay * 0.5 * (buf[j] + buf[(j + 1) % period])
    pk = float(np.max(np.abs(out[: period * 4]))) + 1e-9
    return (out / pk).astype(np.float32)


def generate_synthetic_song_fixture(
    *,
    bpm: float = 120.0,
    bars: list[int] | None = None,
    cent_offset: float = 0.0,
    seed: int = 42,
    sample_rate: int = 22050,
) -> dict[str, Any]:
    """Generate mix, bass stem, and exact ground-truth beats/downbeats/notes in memory."""
    rng = np.random.default_rng(seed)
    bar_lengths = bars or ([4] * 4 + [2] + [4] * 4 + [3] + [4] * 4)
    beat_sec = 60.0 / float(bpm)
    t_cur = 0.5
    beats: list[float] = []
    downbeats: list[float] = []
    for nb in bar_lengths:
        for k in range(nb):
            if k == 0:
                downbeats.append(round(t_cur, 4))
            beats.append(round(t_cur, 4))
            t_cur += beat_sec

    total_sec = t_cur + 1.0
    n_samples = int(round(total_sec * sample_rate))
    bass = np.zeros(n_samples, dtype=np.float32)
    drums = np.zeros(n_samples, dtype=np.float32)
    roots = [33, 38, 36, 31]  # A1, D2, C2, G1
    notes: list[dict[str, Any]] = []

    def _add(dst: np.ndarray, sig: np.ndarray, t0: float) -> None:
        i0 = int(round(t0 * sample_rate))
        if i0 < 0 or i0 >= len(dst):
            return
        end = min(len(dst), i0 + len(sig))
        dst[i0:end] += sig[: end - i0]

    kick_t = np.arange(int(round(0.18 * sample_rate)), dtype=np.float32) / float(
        sample_rate
    )
    kick = (
        0.85
        * np.sin(
            2.0 * np.pi * np.cumsum(110.0 * np.exp(-18.0 * kick_t) + 45.0) / sample_rate
        )
        * np.exp(-14.0 * kick_t)
    ).astype(np.float32)
    snare_t = np.arange(int(round(0.12 * sample_rate)), dtype=np.float32) / float(
        sample_rate
    )
    snare = (0.55 * rng.normal(0, 1, len(snare_t)) * np.exp(-24.0 * snare_t)).astype(
        np.float32
    )

    bi = 0
    for c_idx, nb in enumerate(bar_lengths):
        root_m = roots[c_idx % len(roots)]
        for k in range(nb):
            tb = beats[bi]
            bi += 1
            _add(drums, kick if k % 2 == 0 else snare, tb)
            # Pedaled 8th notes on bar 0, 2, ... and root-fifth on odd bars
            if c_idx % 2 == 0:
                for sub in (0.0, 0.5):
                    t_n = round(tb + sub * beat_sec, 4)
                    f0 = 440.0 * (2.0 ** ((root_m - 69 + cent_offset / 100.0) / 12.0))
                    _add(bass, _ks_pluck(f0, 0.45 * beat_sec, sample_rate, rng), t_n)
                    notes.append(
                        {"t": t_n, "midi": root_m, "repeated": bool(sub > 0 or k > 0)}
                    )
            else:
                p_m = root_m + (7 if k % 2 else 0)
                f0 = 440.0 * (2.0 ** ((p_m - 69 + cent_offset / 100.0) / 12.0))
                _add(bass, _ks_pluck(f0, 0.85 * beat_sec, sample_rate, rng), tb)
                notes.append({"t": tb, "midi": p_m, "repeated": False})

    mix = 0.6 * bass + 0.4 * drums
    pk_m = float(np.max(np.abs(mix))) + 1e-9
    mix = (mix / pk_m * 0.9).astype(np.float32)
    bass_stem = bass + 0.03 * drums
    pk_b = float(np.max(np.abs(bass_stem))) + 1e-9
    bass_stem = (bass_stem / pk_b * 0.9).astype(np.float32)
    return {
        "sample_rate": sample_rate,
        "bpm": bpm,
        "bars": bar_lengths,
        "beats": beats,
        "downbeats": downbeats,
        "notes": notes,
        "mix": mix,
        "bass_stem": bass_stem,
        "duration": total_sec,
    }
