"""Stereo A/B headphone QA renders, beat/downbeat click tracks, and batch reliability triage."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.ml.guitar_acoustics import phase_safe_stereo_to_mono
from src.ml.tab_note_utils import STANDARD_OPEN_MIDI, note_dur, note_pitch, note_time


def synthesize_tab_audio(
    notes: list[dict[str, Any]],
    duration_sec: float,
    sample_rate: int = 22050,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> np.ndarray:
    """Synthesize a clean harmonic plucked-string preview of chart notes (respecting bends)."""
    n_total = max(1, int(round(max(0.1, float(duration_sec)) * sample_rate)))
    out = np.zeros(n_total, dtype=np.float32)
    for n in notes:
        t0 = note_time(n)
        d0 = max(0.06, min(3.0, note_dur(n)))
        i0 = max(0, int(round(t0 * sample_rate)))
        i1 = min(n_total, int(round((t0 + d0) * sample_rate)))
        if i1 <= i0:
            continue
        midi_p = note_pitch(n, open_midi)
        f0 = 440.0 * (2.0 ** ((midi_p - 69) / 12.0))
        t_local = np.arange(i1 - i0, dtype=np.float64) / float(sample_rate)
        bend_pts = n.get("bend_points")
        if isinstance(bend_pts, list) and len(bend_pts) >= 2:
            bt = np.asarray([float(p["t"]) - t0 for p in bend_pts], dtype=np.float64)
            bv = np.asarray([float(p["v"]) for p in bend_pts], dtype=np.float64)
            semi = np.interp(t_local, bt, bv, left=bv[0], right=bv[-1])
            inst_f = f0 * (2.0 ** (semi / 12.0))
            phase = 2.0 * np.pi * np.cumsum(inst_f) / float(sample_rate)
        else:
            phase = 2.0 * np.pi * f0 * t_local
        env = np.exp(-3.2 * t_local) * np.minimum(1.0, t_local / 0.008)
        wave = (
            0.55 * np.sin(phase)
            + 0.25 * np.sin(2.0 * phase)
            + 0.12 * np.sin(3.0 * phase)
        ) * env
        out[i0:i1] += wave.astype(np.float32)
    pk = float(np.max(np.abs(out)))
    if pk > 1e-6:
        out = (out / pk * 0.85).astype(np.float32)
    return out


def render_stereo_ab_audio(
    stem_audio: np.ndarray,
    notes: list[dict[str, Any]],
    sample_rate: int,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
) -> np.ndarray:
    """Render hard-panned stereo A/B audio: Left = isolated stem, Right = synthesized tab."""
    left = phase_safe_stereo_to_mono(stem_audio).astype(np.float32, copy=False)
    pk_l = float(np.max(np.abs(left)))
    if pk_l > 1e-6:
        left = (left / pk_l * 0.85).astype(np.float32)
    duration_sec = float(len(left)) / float(max(1, sample_rate))
    right = synthesize_tab_audio(notes, duration_sec, sample_rate, open_midi=open_midi)
    n = min(len(left), len(right))
    return np.stack([left[:n], right[:n]], axis=-1).astype(np.float32)


def render_beat_click_audio(
    mix_audio: np.ndarray,
    beats: list[dict[str, Any]],
    sample_rate: int,
) -> np.ndarray:
    """Overlay 1800 Hz downbeat and 1200 Hz beat clicks onto attenuated mix audio."""
    mono = phase_safe_stereo_to_mono(mix_audio).astype(np.float32, copy=True) * 0.65
    click_len = max(1, int(round(0.030 * sample_rate)))
    tt = np.arange(click_len, dtype=np.float32) / float(sample_rate)
    env = np.exp(-120.0 * tt).astype(np.float32)
    click_hi = (0.50 * np.sin(2.0 * np.pi * 1800.0 * tt) * env).astype(np.float32)
    click_lo = (0.40 * np.sin(2.0 * np.pi * 1200.0 * tt) * env).astype(np.float32)

    for b in beats:
        t_b = float(b.get("time", 0.0))
        idx = int(round(t_b * sample_rate))
        if idx < 0 or idx >= len(mono):
            continue
        is_downbeat = int(b.get("measure", -1)) > 0
        clk = click_hi if is_downbeat else click_lo
        end = min(len(mono), idx + len(clk))
        mono[idx:end] += clk[: end - idx]

    pk = float(np.max(np.abs(mono)))
    if pk > 0.95:
        mono = (mono / pk * 0.95).astype(np.float32)
    return mono


def compute_chart_reliability(summary: dict[str, Any]) -> dict[str, Any]:
    """Classify overall chart reliability (high / medium / low) with actionable reasons."""
    reasons: list[str] = []
    meter = summary.get("meter_map") or summary.get("beat_meter") or {}
    if isinstance(meter, dict):
        conf = meter.get("downbeat_confidence")
        if isinstance(conf, (int, float)) and float(conf) < 0.70:
            reasons.append("doubtful_downbeat")
        odd_bars = meter.get("odd_bars") or []
        if isinstance(odd_bars, list) and len(odd_bars) >= 5:
            reasons.append("many_odd_bars")
        unstable_pct = meter.get("unstable_beats_pct")
        if isinstance(unstable_pct, (int, float)) and float(unstable_pct) >= 15.0:
            reasons.append("unsteady_tempo")

    vocal_rev = summary.get("vocal_octave_review") or {}
    if isinstance(vocal_rev, dict):
        warns = vocal_rev.get("warnings") or []
        if isinstance(warns, list) and len(warns) >= 3:
            reasons.append("high_vocal_octave_warnings")

    note_count = int(summary.get("notes", 0) or 0)
    if note_count < 10:
        reasons.append("very_few_notes")

    level = ("high", "medium", "low")[min(2, len(reasons))]
    return {"level": level, "reasons": reasons}
