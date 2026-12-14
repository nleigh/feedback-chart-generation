"""Measure rhythm transients without treating a transient as a mute label."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import find_peaks, resample_poly, stft

from src.ml.tab_note_utils import note_dur, note_time
from src.models.chord_events import flatten_chord_notes

_RATE = 16000
_HOP = 128 / _RATE
_RADIUS = 0.04
_CONTROL_SHIFT = 0.075


def guitar_attack_groups(aligned: dict) -> list[dict]:
    """Collapse reference string attacks into pitched, muted or mixed score beats."""
    grouped: dict[tuple[int, str], dict] = {}
    for kind in ("pitched", "muted"):
        for note in aligned[kind]:
            t = float(note["recording_t"])
            if not math.isfinite(t) or t < 0:
                raise ValueError("Expected a finite nonnegative recording timestamp")
            key = int(note["bar"]), str(note["quarter"])
            row = grouped.setdefault(
                key, dict(bar=key[0], quarter=key[1], times=[], kinds=set())
            )
            row["times"].append(t)
            row["kinds"].add(kind)
    return sorted(
        (
            dict(
                bar=row["bar"],
                quarter=row["quarter"],
                t=min(row["times"]),
                attacks=len(row["times"]),
                kind=next(iter(row["kinds"])) if len(row["kinds"]) == 1 else "mixed",
            )
            for row in grouped.values()
        ),
        key=lambda row: row["t"],
    )


def transient_flux(path: Path) -> tuple[np.ndarray, float]:
    """Return positive high-band spectral flux from stereo-power energy."""
    with sf.SoundFile(path) as stream:
        rate = stream.samplerate
        duration = len(stream) / rate
        if not 1 <= duration <= 600 or stream.channels not in (1, 2):
            raise ValueError(
                "Use mono or stereo audio between one second and ten minutes"
            )
        audio = stream.read(dtype="float32", always_2d=True)
    divisor = math.gcd(rate, _RATE)
    audio = resample_poly(audio, _RATE // divisor, rate // divisor, axis=0)
    freq, _, spec = stft(audio, _RATE, nperseg=512, noverlap=384, axis=0)
    band = (freq >= 900) & (freq <= 6000)
    power = np.mean(np.abs(spec[band]) ** 2, axis=1)
    log_amplitude = np.log1p(np.sqrt(power) * 1000)
    flux = np.mean(
        np.maximum(np.diff(log_amplitude, axis=1, prepend=log_amplitude[:, :1]), 0),
        axis=0,
    )
    return flux, duration


def local_attack_groups(arrangement: dict, guitar: np.ndarray) -> list[dict]:
    """Review strong guitar-stem peaks away from chart attacks alongside controls."""
    notes = sorted(flatten_chord_notes(arrangement), key=note_time)
    times = np.array([note_time(note) for note in notes])
    ends = times + [note_dur(note) for note in notes]
    peaks, _ = find_peaks(
        guitar,
        height=max(1e-6, float(np.quantile(guitar, 0.90))),
        distance=round(0.10 / _HOP),
    )
    groups = []
    for peak in peaks:
        t = float(peak * _HOP)
        left = np.searchsorted(times, t - 0.07)
        right = np.searchsorted(times, t + 0.07, side="right")
        if left == right:
            groups.append(
                dict(
                    kind="off_chart_peak",
                    t=t,
                    overlapping_sustain=bool(np.any(ends[:left] > t)),
                )
            )
    attack_time = -math.inf
    for t in times:
        if t - attack_time >= 0.04:
            attack_time = float(t)
            groups.append(dict(kind="chart_attack", t=attack_time))
    return sorted(groups, key=lambda row: row["t"])


def review_transient_groups(
    groups: list[dict], guitar: np.ndarray, drums: np.ndarray, duration: float
) -> dict:
    """Rank attacks against time shifts and mark coincident drum transients."""
    guitar_floor = float(np.quantile(guitar, 0.90))
    drum_floor = float(np.quantile(drums, 0.90))

    def peak(flux: np.ndarray, t: float, radius: float) -> tuple[float, float]:
        left = max(0, math.ceil((t - radius) / _HOP))
        right = min(len(flux), math.floor((t + radius) / _HOP) + 1)
        if right <= left:
            return 0.0, t
        index = left + int(np.argmax(flux[left:right]))
        return float(flux[index]), index * _HOP

    cases = []
    for group in groups:
        t = group["t"]
        if not _CONTROL_SHIFT + _RADIUS <= t < duration - _CONTROL_SHIFT - _RADIUS:
            cases.append(dict(group, status="outside_audio"))
            continue
        strength, time = peak(guitar, t, _RADIUS)
        prior, _ = peak(guitar, t - _CONTROL_SHIFT, 0.03)
        later, _ = peak(guitar, t + _CONTROL_SHIFT, 0.03)
        drum, _ = peak(drums, time, 0.016)
        supported = strength > max(1e-6, guitar_floor, prior, later)
        coincident = drum > max(1e-6, drum_floor)
        status = (
            "guitar_and_drum_transient"
            if supported and coincident
            else "guitar_transient"
            if supported
            else "unclear"
        )
        cases.append(
            dict(
                group,
                guitar_flux=strength,
                guitar_peak_t=time,
                earlier_control=prior,
                later_control=later,
                drum_flux=drum,
                status=status,
            )
        )
    counts = {}
    kinds = {row["kind"] for row in cases}
    if kinds <= {"pitched", "muted", "mixed"}:
        kinds = {"pitched", "muted", "mixed"}
    for kind in sorted(kinds):
        rows = [row for row in cases if row["kind"] == kind]
        counts[kind] = {
            "score_beats": len(rows),
            **{
                status: sum(row["status"] == status for row in rows)
                for status in (
                    "guitar_transient",
                    "guitar_and_drum_transient",
                    "unclear",
                    "outside_audio",
                )
            },
        }
    return dict(
        cases=cases,
        counts=counts,
        guitar_floor=guitar_floor,
        drum_floor=drum_floor,
        expected_radius_sec=_RADIUS,
        time_control_shift_sec=_CONTROL_SHIFT,
    )
