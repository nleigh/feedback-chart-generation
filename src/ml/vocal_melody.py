"""Phrase-level vocal-to-guitar arrangement over repeating accompaniment."""

from __future__ import annotations

from bisect import bisect_left
from typing import Any

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import stft

VALID_MELODY_MODES = ("adaptive", "instrument", "vocal")


def vocal_tail_end(
    frames: dict[str, np.ndarray],
    *,
    onset: float,
    end: float,
    limit: float,
    source_midi: int,
) -> float:
    """Continue an existing sung pitch through contiguous voiced support."""
    times = frames["t"]
    if len(times) < 2 or limit <= end:
        return end
    hop = float(np.median(np.diff(times)))
    reference = (times >= max(onset, end - 0.2)) & (times < end)
    if not reference.any() or not 0 < hop <= 0.04:
        return end
    floor = max(0.003, 0.30 * float(np.median(frames["rms"][reference])))
    left, right = np.searchsorted(times, [end, limit])
    pitch = 69 + 12 * np.log2(np.maximum(frames["f0"][left:right], 1) / 440)
    support = (
        frames["voiced"][left:right]
        & (frames["prob"][left:right] >= 0.20)
        & (frames["rms"][left:right] >= floor)
        & (np.abs(pitch - source_midi) <= 0.75)
    )
    last = end
    for t in times[left:right][support]:
        if t - last > 0.065:
            break
        last = float(t)
    extension = min(limit, last + hop) if last > end else end
    return round(extension, 4) if extension - end >= 0.08 else end


def vocal_notes_from_frames(frames: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Keep sustained voiced pitches while rejecting silence and unpitched speech."""
    times, f0, probability, rms, voiced = (
        np.asarray(frames[key]) for key in ("t", "f0", "prob", "rms", "voiced")
    )
    if not len(times):
        return []
    if not all(len(value) == len(times) for value in (f0, probability, rms, voiced)):
        raise ValueError("Vocal frames must share one timeline")
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Vocal frame times must increase")
    hop = float(np.median(np.diff(times)))
    midi = np.rint(69 + 12 * np.log2(np.maximum(f0, 1) / 440)).astype(int)
    midi = median_filter(midi, size=3, mode="nearest")
    gate = (
        voiced.astype(bool)
        & np.isfinite(f0)
        & (f0 > 0)
        & (probability >= 0.6)
        & (rms >= max(0.003, float(np.percentile(rms, 85)) * 0.10))
    )
    labels = np.where(gate, midi, -1)
    notes = []
    start = 0
    for stop in range(1, len(labels) + 1):
        if (
            stop < len(labels)
            and labels[stop] == labels[start]
            and times[stop] - times[stop - 1] < 1.5 * hop
        ):
            continue
        duration = float(times[stop - 1] - times[start] + hop)
        if labels[start] >= 0 and duration >= 0.099:
            notes.append(
                {
                    "t": round(float(times[start]), 5),
                    "d": round(duration, 5),
                    "midi": int(labels[start]),
                    "voiced_probability": float(np.mean(probability[start:stop])),
                    "vocal_rms": float(np.mean(rms[start:stop])),
                }
            )
        start = stop
    return notes


def vocal_phrases(notes: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group whole vocal phrases, retaining brief rests between sung notes."""
    phrases: list[list[dict[str, Any]]] = []
    for note in sorted(notes, key=lambda n: n["t"]):
        if (
            not phrases
            or note["t"] - (phrases[-1][-1]["t"] + phrases[-1][-1]["d"]) > 0.65
        ):
            phrases.append([])
        phrases[-1].append(dict(note))
    return [
        phrase
        for phrase in phrases
        if len(phrase) >= 2 and sum(n["d"] for n in phrase) >= 0.4
    ]


def loop_similarity(
    audio: np.ndarray, sample_rate: int, start: float, end: float, period: float
) -> float:
    """Compare phase-safe instrumental spectra with both adjacent loop cycles."""
    if period <= 0:
        return 0.0
    audio = np.asarray(audio)
    if audio.ndim == 1:
        audio = audio[:, None]

    def profile(left: float) -> np.ndarray | None:
        a, b = round(left * sample_rate), round((left + end - start) * sample_rate)
        if a < 0 or b > len(audio) or b - a < 512:
            return None
        _, _, spectrum = stft(
            audio[a:b].T, fs=sample_rate, nperseg=512, noverlap=352, boundary=None
        )
        power = np.mean(abs(spectrum) ** 2, axis=0)
        frequency = np.fft.rfftfreq(512, 1 / sample_rate)
        return np.sqrt(power[(frequency >= 80) & (frequency <= 1800)]).ravel()

    current = profile(start)
    if current is None or np.linalg.norm(current) < 1e-5:
        return 0.0
    scores = []
    for shift in (-period, period):
        other = profile(start + shift)
        if other is None or np.linalg.norm(other) < 1e-5:
            continue
        count = min(len(current), len(other))
        scores.append(
            float(
                np.dot(current[:count], other[:count])
                / (np.linalg.norm(current[:count]) * np.linalg.norm(other[:count]))
            )
        )
    return float(np.mean(scores)) if len(scores) == 2 else 0.0


def repeated_note_fraction(
    notes: list[dict[str, Any]], start: float, end: float, period: float
) -> tuple[float, int]:
    """Measure repeated instrumental pitches and attacks across neighbouring cycles."""
    notes = [n for n in notes if n.get("layer") != "vocal_to_guitar"]
    by_pitch: dict[int, list[float]] = {}
    for note in notes:
        by_pitch.setdefault(int(note["midi"]), []).append(float(note["t"]))
    for times in by_pitch.values():
        times.sort()
    selected = [n for n in notes if start <= n["t"] < end]
    matched = 0
    for note in selected:
        times = by_pitch[int(note["midi"])]
        found = False
        for offset in (-2, -1, 1, 2):
            target = note["t"] + offset * period
            index = bisect_left(times, target)
            if any(
                abs(times[j] - target) <= 0.15
                for j in (index - 1, index)
                if 0 <= j < len(times)
            ):
                found = True
                break
        matched += found
    return matched / max(1, len(selected)), len(selected)


def _first_changing_attack(
    notes: list[dict[str, Any]],
    audio: np.ndarray,
    rate: int,
    start: float,
    end: float,
    period: float,
) -> tuple[float, float] | None:
    for attack in sorted(
        {
            n["t"]
            for n in notes
            if start <= n["t"] < end and n.get("layer") == "lead_foreground"
        }
    ):
        left, right = attack - 0.045, attack + 0.16
        if left < period or right + period > len(audio) / rate:
            continue
        fraction, _ = repeated_note_fraction(notes, attack, attack + 0.001, period)
        if fraction == 1:
            continue
        local = loop_similarity(audio, rate, left, right, period)
        if 0 < local < 0.90:
            return attack, local
    return None


def arrange_vocal_phrases(
    instrument_notes: list[dict[str, Any]],
    vocal_notes: list[dict[str, Any]],
    *,
    instrumental_audio: np.ndarray,
    sample_rate: int,
    loop_report: dict[str, Any],
    open_midi: list[int],
    mode: str = "adaptive",
    vocal_frames: dict[str, np.ndarray] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Follow singing over loops while preserving intros and changing lead phrases."""
    from src.ml.lead_tab_refiner import (
        sanitize_same_string_intervals,
        viterbi_decode_fretboard,
    )

    if mode not in VALID_MELODY_MODES:
        raise ValueError(f"Unknown melody mode: {mode}")
    report: dict[str, Any] = {
        "mode": mode,
        "phrases": [],
        "inserted": 0,
        "superseded": 0,
        "review_status": "pending",
    }
    if mode == "instrument" or (
        mode == "adaptive" and not loop_report.get("loop_detected")
    ):
        report["status"] = "instrument_preserved"
        return [dict(n) for n in instrument_notes], report
    period = float(loop_report.get("loop_period_sec") or 0)
    intro_end = max(
        (float(w["end_sec"]) for w in loop_report.get("build_layer_windows", [])),
        default=0.0,
    )
    additions, intervals = [], []
    prev_median_midi: float | None = None
    for phrase in vocal_phrases(vocal_notes):
        start, end = phrase[0]["t"], phrase[-1]["t"] + phrase[-1]["d"]
        if start < intro_end:
            report["phrases"].append(
                {
                    "start": start,
                    "end": end,
                    "selected": False,
                    "reason": "loop_build_intro",
                }
            )
            continue
        similarity = loop_similarity(
            instrumental_audio, sample_rate, start, end, period
        )
        repeated, count = (
            repeated_note_fraction(instrument_notes, start, end, period)
            if period > 0
            else (0.0, 0)
        )
        confidence = float(np.mean([n["voiced_probability"] for n in phrase]))
        segment = instrumental_audio[
            round(start * sample_rate) : round(end * sample_rate)
        ]
        instrument_rms = (
            float(np.sqrt(np.mean(np.asarray(segment, dtype=np.float64) ** 2)))
            if len(segment)
            else 0.0
        )
        vocal_presence = float(
            np.mean([n.get("vocal_rms", 0.0) for n in phrase])
        ) / max(instrument_rms, 1e-5)
        choose = confidence >= 0.65 and (
            mode == "vocal"
            or (
                similarity >= 0.90
                and vocal_presence >= 0.35
                and (repeated >= 0.6 or count / max(end - start, 0.1) <= 0.6)
            )
        )
        row = {
            "start": start,
            "end": end,
            "selected": choose,
            "instrument_repeat_similarity": similarity,
            "repeated_note_fraction": repeated,
            "vocal_confidence": confidence,
            "vocal_to_instrument_rms_ratio": vocal_presence,
            "reason": "vocal_over_loop"
            if choose
            else "changing_or_uncertain_instrument",
        }
        report["phrases"].append(row)
        if not choose:
            continue
        if (
            mode == "adaptive"
            and (
                change := _first_changing_attack(
                    instrument_notes,
                    instrumental_audio,
                    sample_rate,
                    start,
                    end,
                    period,
                )
            )
            is not None
        ):
            attack, local = change
            row["protected_lead"] = {"attack": attack, "loop_similarity": local}
            phrase = [n for n in phrase if n["t"] < attack]
            for note in phrase:
                note["d"] = min(note["d"], attack - note["t"])
            if (
                len(phrase) < 2
                or sum(n["d"] for n in phrase) < 0.4
                or np.mean([n["voiced_probability"] for n in phrase]) < 0.65
            ):
                row.update(selected=False, reason="changing_lead_inside_phrase")
                continue
            end = phrase[-1]["t"] + phrase[-1]["d"]
            row.update(end=end, reason="vocal_until_changing_lead")
        if mode == "adaptive" and vocal_frames is not None and period > 0:
            tail = phrase[-1]
            limit = min(
                end + 0.60,
                len(instrumental_audio) / sample_rate,
                min(
                    (n["t"] for n in vocal_notes if n["t"] > tail["t"]),
                    default=float("inf"),
                ),
            )
            proposed = vocal_tail_end(
                vocal_frames,
                onset=tail["t"],
                end=end,
                limit=limit,
                source_midi=tail["midi"],
            )
            if proposed > end:
                tail_report = {
                    "onset": tail["t"],
                    "source_midi": int(tail["midi"]),
                    "previous_end": end,
                    "proposed_end": proposed,
                }
                row["tail"] = tail_report
                for attack in sorted(
                    {n["t"] for n in instrument_notes if end <= n["t"] < proposed}
                ):
                    fraction, _ = repeated_note_fraction(
                        instrument_notes, attack, attack + 0.001, period
                    )
                    if fraction < 1 or any(
                        n.get("layer") != "lead_foreground"
                        for n in instrument_notes
                        if n["t"] == attack
                    ):
                        tail_report["protected_attack"] = attack
                        proposed = attack
                        break
                local_start = max(start, end - 0.16)
                if (
                    proposed - end >= 0.08
                    and loop_similarity(
                        instrumental_audio, sample_rate, local_start, proposed, period
                    )
                    >= 0.90
                ):
                    tail["d"] = round(proposed - tail["t"], 4)
                    end = proposed
                tail_report["end"] = end
                tail_report["extended"] = end > tail_report["previous_end"]
                row["end"] = end
        shifts = [
            shift
            for shift in (0, 12, -12, 24, -24)
            if all(
                any(0 <= n["midi"] + shift - pitch <= 19 for pitch in open_midi)
                for n in phrase
            )
        ]
        if not shifts:
            row.update(selected=False, reason="vocal_phrase_outside_guitar_range")
            continue
        raw_median = float(np.median([n["midi"] for n in phrase]))
        if 0 in shifts and 43.0 <= raw_median <= 76.0:
            shift = 0
        else:

            def _shift_cost(candidate: int) -> float:
                med = raw_median + candidate
                reg_pen = max(0.0, 55.0 - med) + max(0.0, med - 76.0)
                cont_pen = (
                    0.5 * abs(med - prev_median_midi)
                    if prev_median_midi is not None
                    else 0.0
                )
                return reg_pen + cont_pen + 0.05 * abs(candidate)

            shift = min(shifts, key=_shift_cost)
        prev_median_midi = raw_median + shift
        arranged = [
            dict(
                n,
                midi=n["midi"] + shift,
                source_midi=n["midi"],
                arrangement_octave_shift=shift,
                layer="vocal_to_guitar",
                source="isolated_vocal_melody",
                sus=n["d"],
            )
            for n in phrase
        ]
        for note in arranged:
            string, fret = min(
                (
                    (s, note["midi"] - pitch)
                    for s, pitch in enumerate(open_midi)
                    if 0 <= note["midi"] - pitch <= 19
                ),
                key=lambda position: position[1],
            )
            note.update(string=string, fret=fret)
        arranged = viterbi_decode_fretboard(arranged, open_midi=open_midi, max_fret=19)
        additions.extend(arranged)
        intervals.append((start, end))
        row["octave_shift"] = shift
        row["notes"] = len(arranged)
    if not additions:
        report.update(status="instrument_preserved", intervals=[])
        return [dict(n) for n in instrument_notes], report
    from src.ml.tab_note_utils import (
        clip_shortened_note_bend,
        note_dur,
        note_fret,
        note_string,
        note_time,
        set_time_dur_sf,
    )

    kept = []
    for original in instrument_notes:
        note = dict(original)
        orig_t = note_time(original)
        orig_d = note_dur(original)
        if any(start <= orig_t < end for start, end in intervals):
            report["superseded"] += 1
            continue
        shortened_d = orig_d
        for start, _ in intervals:
            if orig_t < start < orig_t + shortened_d:
                shortened_d = min(shortened_d, max(0.001, start - orig_t))
        if shortened_d < orig_d:
            note = set_time_dur_sf(
                note, orig_t, shortened_d, note_string(original), note_fret(original)
            )
            note["sus"] = note["d"]
            clip_shortened_note_bend(original, note)
        kept.append(note)
    report.update(
        status="vocal_phrases_arranged" if additions else "instrument_preserved",
        inserted=len(additions),
        intervals=intervals,
    )
    return sanitize_same_string_intervals(
        sorted(kept + additions, key=lambda n: n["t"])
    ), report


def blend_arrangement_audio(
    instrumental: np.ndarray, vocals: np.ndarray, sample_rate: int, intervals: list
) -> np.ndarray:
    """Provide the actual selected voice to downstream QA and isolated playback."""
    if len(instrumental) != len(vocals):
        raise ValueError("Vocal and instrumental audio must share sample alignment")
    if instrumental.shape != vocals.shape:
        if instrumental.ndim == 1 and vocals.ndim == 2:
            vocals = np.mean(vocals, axis=1, dtype=np.float32)
        elif (
            instrumental.ndim == 2
            and vocals.ndim == 2
            and instrumental.shape[1] == 1
            and vocals.shape[1] > 1
        ):
            vocals = np.mean(vocals, axis=1, keepdims=True, dtype=np.float32)
        elif instrumental.ndim == 2 and vocals.ndim == 1 and instrumental.shape[1] >= 1:
            vocals = np.repeat(vocals[:, None], instrumental.shape[1], axis=1)
        elif (
            instrumental.ndim == 2
            and vocals.ndim == 2
            and vocals.shape[1] == 1
            and instrumental.shape[1] > 1
        ):
            vocals = np.repeat(vocals, instrumental.shape[1], axis=1)
        else:
            raise ValueError("Vocal and instrumental audio must share sample alignment")
    result = instrumental.copy()
    for start, end in intervals:
        a, b = (
            max(0, round(start * sample_rate)),
            min(len(result), round(end * sample_rate)),
        )
        weights = np.ones(b - a, dtype=np.float32)
        fade = min(round(0.02 * sample_rate), len(weights) // 2)
        if fade:
            weights[:fade] = np.linspace(0, 1, fade)
            weights[-fade:] = np.linspace(1, 0, fade)
        if result.ndim == 2:
            weights = weights[:, None]
        result[a:b] = instrumental[a:b] * (1 - weights) + vocals[a:b] * weights
    return result
