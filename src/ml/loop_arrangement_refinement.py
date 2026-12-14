"""Evidence checks for reviewed looper arrangement candidates."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import product
import math

import numpy as np
from scipy.signal import find_peaks, resample_poly, stft
import soundfile as sf

from src.formatting.chord_shapes import (
    OPEN_FINGERINGS,
    QUALITIES,
    chord_fingers,
    chord_name,
)
from src.ml.tab_note_utils import (
    note_dur,
    note_fret,
    note_string,
    note_time,
    serialize_feedback_arrangement_notes,
)
from src.models.chord_events import flatten_chord_notes
from src.models.playability import validate_string_intervals


def chord_candidate(
    audio: sf.SoundFile,
    start: float,
    end: float,
    frets: list[int],
    opened: tuple[int, ...],
) -> dict:
    """Screen a compact grip against sustained pitch-class peaks in an aligned stem."""
    valid = (
        len(frets) == len(opened) == 6
        and all(
            isinstance(f, int) and not isinstance(f, bool) and -1 <= f <= 24
            for f in frets
        )
        and 0 <= start < end <= len(audio) / audio.samplerate
    )
    positive = [f for f in frets if f > 0]
    pitches = [p + f for p, f in zip(opened, frets) if f >= 0] if valid else []
    if (
        len(set(p % 12 for p in pitches)) < 3
        or (positive and max(positive) - min(positive) > 2)
        or any(f > 0 and finger < 1 for f, finger in zip(frets, chord_fingers(frets)))
    ):
        raise ValueError("Expected a compact six-string grip with three pitch classes")
    support, _, _ = _window_pitch_evidence(audio, start, end)
    fractions = {pc: support[pc] for pc in sorted({p % 12 for p in pitches})}
    return {
        "name": chord_name(pitches),
        "pitch_class_support": fractions,
        "accepted": min(fractions.values()) >= 0.18,
    }


def _window_pitch_evidence(
    audio: sf.SoundFile, start: float, end: float, *, relative_floor: float = 0.0
) -> tuple[tuple[float, ...], tuple[float, ...], float]:
    sr = audio.samplerate
    left = start + 0.08
    right = min(end, start + 1.4)
    if right - left < 0.3:
        raise ValueError("Chord candidate requires at least 380 ms of audio")
    audio.seek(round(left * sr))
    y = audio.read(round((right - left) * sr), always_2d=True)
    rms = float(np.sqrt(np.mean(y**2)))
    divisor = math.gcd(sr, 16000)
    y = resample_poly(y, 16000 // divisor, sr // divisor, axis=0)
    freq, _, spec = stft(
        y, 16000, nperseg=4096, noverlap=3776, nfft=16384, axis=0, boundary=None
    )
    power = np.mean(np.abs(spec) ** 2, axis=1)
    support: Counter[int] = Counter()
    bass: Counter[int] = Counter()
    for frame in power.T:
        peaks = find_peaks(frame)[0]
        band = peaks[(freq[peaks] >= 60) & (freq[peaks] < 900)]
        strongest = sorted(band, key=lambda i: frame[i], reverse=True)[:6]
        floor = (
            max(1e-8, relative_floor * float(frame[strongest[0]]))
            if strongest
            else 1e-8
        )
        pcs = set()
        bass_pc = None
        for i in strongest:
            if frame[i] < floor:
                continue
            p = 69 + 12 * np.log2(freq[i] / 440)
            if abs(p - round(p)) < 0.25:
                pcs.add(round(p) % 12)
                if bass_pc is None and freq[i] < 300:
                    bass_pc = round(p) % 12
        if bass_pc is not None:
            bass[bass_pc] += 1
        support.update(pcs)
    return (
        tuple(round(support[pc] / len(power.T), 3) for pc in range(12)),
        tuple(round(bass[pc] / len(power.T), 3) for pc in range(12)),
        rms,
    )


def _keyboard_harmony(
    support: tuple[float, ...], bass: tuple[float, ...]
) -> tuple[frozenset[int], int] | None:
    matches: dict[frozenset[int], float] = {}
    for root in range(12):
        for quality, intervals in QUALITIES:
            if len(intervals) not in {3, 4} or quality in {"aug", "dim7"}:
                continue
            pitch_classes = frozenset((root + interval) % 12 for interval in intervals)
            fifth = (root + 7) % 12
            if len(intervals) == 4 and fifth in pitch_classes and support[fifth] < 0.33:
                pitch_classes -= {fifth}
            if min(support[pc] for pc in pitch_classes) < 0.33:
                continue
            if any(
                value >= 0.72
                for pc, value in enumerate(support)
                if pc not in pitch_classes
            ):
                continue
            score = sum(support[pc] - 0.46 for pc in pitch_classes) + 0.22 * bass[root]
            matches[pitch_classes] = max(matches.get(pitch_classes, -math.inf), score)
    ranked = sorted(matches, key=matches.__getitem__, reverse=True)
    if not ranked or (
        len(ranked) > 1 and matches[ranked[0]] - matches[ranked[1]] < 0.12
    ):
        return None
    best = ranked[0]
    lowest = max(range(12), key=bass.__getitem__)
    if lowest not in best or bass[lowest] < 0.5:
        return None
    return best, lowest


def _compact_keyboard_grip(
    classes: frozenset[int], bass: int, opened: tuple[int, ...]
) -> list[int] | None:
    candidates: set[tuple[int, ...]] = set()
    for start in range(15):
        low = max(0, start)
        high = 3 if start == 0 else start + 2
        options = [
            [-1, *(f for f in range(low, high + 1) if (op + f) % 12 in classes)]
            for op in opened
        ]
        for frets in product(*options):
            strings = [s for s, f in enumerate(frets) if f >= 0]
            if len(strings) < len(classes) or strings[-1] - strings[0] + 1 != len(
                strings
            ):
                continue
            pitches = [opened[s] + frets[s] for s in strings]
            if min(pitches) % 12 != bass or {p % 12 for p in pitches} != classes:
                continue
            if any(
                f > 0 and finger < 1
                for f, finger in zip(frets, chord_fingers(list(frets)))
            ):
                continue
            candidates.add(frets)
    if not candidates:
        return None
    return list(
        min(
            candidates,
            key=lambda fs: (
                fs not in OPEN_FINGERINGS,
                max(fs),
                -sum(f >= 0 for f in fs),
                fs,
            ),
        )
    )


def propose_keyboard_loop_chords(
    arrangement: dict,
    keys: sf.SoundFile,
    guitar: sf.SoundFile,
    opened: tuple[int, ...],
) -> list[dict]:
    """Propose compact grips for charted half-bars dominated by the keys stem."""
    beats = arrangement.get("beats", [])
    notes = flatten_chord_notes(arrangement)
    rhythm_attacks = sorted(
        {note_time(n) for n in notes if n.get("layer") == "loop_build_rhythm"}
    )
    if not rhythm_attacks:
        return []
    bars = [i for i, beat in enumerate(beats) if beat["measure"] > 0]
    duration = min(len(keys) / keys.samplerate, len(guitar) / guitar.samplerate)
    proposals = []
    for first, last in zip(bars, bars[1:]):
        if last - first != 4:
            continue
        grid = [float(beats[i]["time"]) for i in (first, first + 2, last)]
        bounds = [
            min(
                (t for t in rhythm_attacks if abs(t - boundary) <= 0.12),
                key=lambda t: abs(t - boundary),
                default=boundary,
            )
            for boundary in grid
        ]
        for start, end in zip(bounds, bounds[1:]):
            if (
                start not in rhythm_attacks
                or not 0 <= start < end <= duration
                or end - start < 0.5
            ):
                continue
            replaced = [n for n in notes if start <= note_time(n) < end]
            if len({note_time(n) for n in replaced}) < 3 or any(
                n.get("layer") != "loop_build_rhythm" for n in replaced
            ):
                continue
            support, bass, keys_rms = _window_pitch_evidence(
                keys, start, end, relative_floor=0.01
            )
            guitar.seek(round(start * guitar.samplerate))
            guitar_audio = guitar.read(round((end - start) * guitar.samplerate))
            guitar_rms = float(np.sqrt(np.mean(guitar_audio**2)))
            if keys_rms < 0.002 or keys_rms < 2.0 * guitar_rms:
                continue
            harmony = _keyboard_harmony(support, bass)
            if harmony is None:
                continue
            classes, low = harmony
            frets = _compact_keyboard_grip(classes, low, opened)
            if frets is not None:
                proposals.append(dict(start=start, end=end, frets=frets))
    return proposals


def apply_keyboard_chord_plan(
    notes: list[dict],
    plan: list[dict],
    keys: sf.SoundFile,
    opened: tuple[int, ...],
    duration: float,
) -> tuple[list[dict], list[dict]]:
    """Prepare only the loop-rhythm replacements whose acoustic and timing checks pass."""
    result = [dict(note) for note in notes]
    decisions = []
    previous_end = 0.0
    for item in plan:
        start, end = round(float(item["start"]), 4), round(float(item["end"]), 4)
        if not previous_end <= start < end <= duration:
            raise ValueError("Chord review windows must be ordered and disjoint")
        previous_end = end
        score = chord_candidate(keys, start, end, item["frets"], opened)
        replaced = [note for note in result if start <= note_time(note) < end]
        held = [
            note
            for note in result
            if note_time(note) < start < note_time(note) + note_dur(note)
        ]
        all_intro = bool(replaced) and all(
            note.get("layer") == "loop_build_rhythm" for note in replaced + held
        )
        room_to_clip = all(start - note_time(note) > 0.001 for note in held)
        decision = dict(
            item, **score, applied=score["accepted"] and all_intro and room_to_clip
        )
        decisions.append(decision)
        if not decision["applied"]:
            continue
        added = serialize_feedback_arrangement_notes(
            [
                dict(
                    t=start,
                    d=min((end - start) * 0.9, end - start - 0.01),
                    string=s,
                    fret=f,
                    layer="loop_build_rhythm",
                )
                for s, f in enumerate(item["frets"])
                if f >= 0
            ],
            opened,
            include_layer=True,
        )
        for note in held:
            note["sus"] = round(start - note_time(note) - 0.001, 4)
        result = [note for note in result if not start <= note_time(note) < end] + added
        inserted_times = {note_time(note) for note in added}
        omitted_pitches: dict[float, list[int]] = defaultdict(list)
        for note in replaced:
            time = note_time(note)
            if time not in inserted_times:
                omitted_pitches[time].append(
                    opened[note_string(note)] + note_fret(note)
                )
        decision.update(
            replaced_notes=len(replaced),
            inserted_notes=len(added),
            omitted_chart_attacks=[
                {"time": time, "midi": sorted(pitches)}
                for time, pitches in sorted(omitted_pitches.items())
            ],
        )
    return result, decisions


def build_keyboard_loop_preview(
    lead: dict,
    keys: sf.SoundFile,
    guitar: sf.SoundFile,
    opened: tuple[int, ...],
    duration: float,
) -> tuple[dict | None, list[dict]]:
    """Build an optional second Lead chart with recomputed grip and level data."""
    from src.ml.chart_arrangement_enhancer import generate_dynamic_difficulty_levels
    from src.ml.lead_tab_refiner import generate_fret_hand_anchors

    if any(
        abs(len(stem) / stem.samplerate - duration) > 0.1 for stem in (keys, guitar)
    ):
        raise ValueError("Keys and guitar stems must share the chart timeline")
    plan = propose_keyboard_loop_chords(lead, keys, guitar, opened)
    notes, decisions = apply_keyboard_chord_plan(
        flatten_chord_notes(lead), plan, keys, opened, duration
    )
    if not any(item["applied"] for item in decisions):
        return None, decisions
    notes.sort(key=lambda note: (note_time(note), note["string"]))
    validate_string_intervals(notes)
    return dict(
        lead,
        name="Lead + Keyboard Chords (Preview)",
        notes=notes,
        chords=[],
        anchors=generate_fret_hand_anchors(notes),
        levels=generate_dynamic_difficulty_levels(
            notes, lead.get("beats"), opened, duration=duration
        ),
        qa_audit=dict(completed=False, status="arrangement_preview"),
    ), decisions
