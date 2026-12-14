"""Spotlight musicality enhancements: neo-soul shells, f0 articulations, pocket fills."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.ml.lead_tab_refiner import (
    STANDARD_OPEN_MIDI,
    _note_dur,
    _note_fret,
    _note_pitch,
    _note_string,
    _note_time,
    sanitize_same_string_intervals,
    valid_guitar_positions,
)
from src.ml.tab_note_utils import clip_note_bend

_NEO_SOUL_TEMPLATES: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...] = (
    ("maj9", (0, 4, 11, 2), (0, 4, 11, 2)),
    ("m9", (0, 3, 10, 2), (0, 3, 10, 2)),
    ("maj7", (0, 4, 11), (0, 4, 11)),
    ("m7", (0, 3, 10), (0, 3, 10)),
    ("7", (0, 4, 10), (0, 4, 10)),
    ("7sus4", (0, 5, 10), (0, 5, 10)),
    ("add9", (0, 4, 2), (0, 4, 2)),
    ("6", (0, 4, 9), (0, 4, 9)),
    ("sus2", (0, 2, 7), (0, 2, 7)),
)


def _best_compact_shell_voicing(
    root_pc: int,
    shell_intervals: tuple[int, ...],
    open_midi: list[int] | tuple[int, ...],
    preferred_fret_center: float = 6.0,
    max_span: int = 3,
    max_fret: int = 17,
) -> list[tuple[int, int, int]]:
    """Build a compact (span <= max_span) 3-4 string guitar shell grip."""
    target_pcs = [(root_pc + iv) % 12 for iv in shell_intervals]
    best_voicing: list[tuple[int, int, int]] = []
    best_cost = float("inf")

    for bass_string in (0, 1, 2):
        open_bass = int(open_midi[bass_string])
        for fret in range(0, max_fret + 1):
            if (open_bass + fret) % 12 != target_pcs[0]:
                continue
            root_midi = open_bass + fret
            chosen: list[tuple[int, int, int]] = [(bass_string, fret, root_midi)]
            used_strings = {bass_string}
            lo_f = max(0, fret - max_span)
            hi_f = min(max_fret, fret + max_span)

            ok = True
            for pc in target_pcs[1:]:
                cands: list[tuple[float, int, int, int]] = []
                for s_idx in range(bass_string + 1, len(open_midi)):
                    if s_idx in used_strings:
                        continue
                    s_open = int(open_midi[s_idx])
                    for cand_f in range(lo_f, hi_f + 1):
                        midi = s_open + cand_f
                        if midi % 12 == pc and midi > root_midi:
                            cands.append(
                                (
                                    abs(cand_f - fret) + 0.1 * s_idx,
                                    s_idx,
                                    cand_f,
                                    midi,
                                )
                            )
                if not cands:
                    ok = False
                    break
                cands.sort(key=lambda item: item[0])
                _, best_s, best_f, best_m = cands[0]
                chosen.append((best_s, best_f, best_m))
                used_strings.add(best_s)

            if not ok:
                continue
            fretted = [f for _, f, _ in chosen if f > 0]
            span = (max(fretted) - min(fretted)) if fretted else 0
            if span > max_span:
                continue
            mean_f = (sum(fretted) / len(fretted)) if fretted else 0.0
            cost = span * 2.0 + abs(mean_f - preferred_fret_center)
            if cost < best_cost:
                best_cost = cost
                best_voicing = chosen

    return best_voicing


def detect_cross_stem_neo_soul_chords(
    bass_notes: list[dict[str, Any]],
    upper_notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    *,
    window_sec: float = 0.25,
    preferred_fret_center: float = 6.0,
    max_span: int = 3,
    include_downbeat_dyads: bool = False,
) -> list[dict[str, Any]]:
    """Combine bass roots and upper piano/other tones into compact neo-soul shells.

    Recognizes rootless upper voicings paired with a bass root across
    ``maj9``, ``m9``, ``maj7``, ``m7``, ``7``, ``7sus4``, ``add9``, ``6``,
    and ``sus2`` templates, emitting playable ``span <= max_span`` guitar
    shell chords. When ``include_downbeat_dyads=True`` and no extended chord
    matches, preserves up to a 2-note upper dyad on strong entries.
    """
    if not bass_notes and not upper_notes:
        return []

    emitted: list[dict[str, Any]] = []
    sorted_bass = sorted(bass_notes, key=_note_time)
    sorted_upper = sorted(upper_notes, key=_note_time)

    for b_note in sorted_bass:
        bt = _note_time(b_note)
        bd = max(0.15, _note_dur(b_note))
        root_midi = int(b_note.get("midi", _note_pitch(b_note, open_midi)))
        root_pc = root_midi % 12

        concurrent_upper = [
            u
            for u in sorted_upper
            if abs(_note_time(u) - bt) <= window_sec
            or (_note_time(u) <= bt <= _note_time(u) + _note_dur(u))
        ]
        upper_pcs = {
            int(u.get("midi", _note_pitch(u, open_midi))) % 12 for u in concurrent_upper
        }
        all_pcs = upper_pcs | {root_pc}

        matched_quality: str | None = None
        matched_shell: tuple[int, ...] = ()
        for quality, req_ivs, shell_ivs in _NEO_SOUL_TEMPLATES:
            req_pcs = {(root_pc + iv) % 12 for iv in req_ivs}
            if req_pcs.issubset(all_pcs):
                matched_quality = quality
                matched_shell = shell_ivs
                break

        if matched_quality is not None:
            voicing = _best_compact_shell_voicing(
                root_pc,
                matched_shell,
                open_midi,
                preferred_fret_center=preferred_fret_center,
                max_span=max_span,
            )
            for s_idx, fret, midi in voicing:
                emitted.append(
                    {
                        "t": round(bt, 4),
                        "d": round(bd, 4),
                        "string": s_idx,
                        "fret": fret,
                        "midi": midi,
                        "role": "neo_soul_shell",
                        "chord_quality": matched_quality,
                    }
                )
        elif include_downbeat_dyads and len(concurrent_upper) >= 2:
            top_two = sorted(
                concurrent_upper,
                key=lambda u: int(u.get("midi", _note_pitch(u, open_midi))),
                reverse=True,
            )[:2]
            used_strings: set[int] = set()
            for u_note in top_two:
                u_midi = int(u_note.get("midi", _note_pitch(u_note, open_midi)))
                cands = [
                    (abs(f - preferred_fret_center), s, f)
                    for s, f in valid_guitar_positions(u_midi, open_midi=open_midi)
                    if s not in used_strings
                ]
                if not cands:
                    continue
                cands.sort(key=lambda item: item[0])
                _, best_s, best_f = cands[0]
                used_strings.add(best_s)
                emitted.append(
                    {
                        "t": round(bt, 4),
                        "d": round(bd, 4),
                        "string": best_s,
                        "fret": best_f,
                        "midi": u_midi,
                        "role": "piano_dyad",
                    }
                )

    return sanitize_same_string_intervals(emitted)


def annotate_spotlight_articulations(
    notes: list[dict[str, Any]],
    f0_times: np.ndarray,
    f0_hz: np.ndarray,
    *,
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    target_roles: tuple[str, ...] = ("sax_lead", "vocal_lead", "spotlight_melody"),
) -> list[dict[str, Any]]:
    """Translate continuous f0 contours on lead/vocal/sax notes into guitar techniques.

    Detects:
    - ``hammer_on`` / ``pull_off`` on legato same-string intervals (1-3 semitones)
    - ``bend`` scoops / ``slide`` glides from continuous f0 pitch ramps
    - ``vibrato`` on sustained notes (>= 0.45s) with 4.0-7.5 Hz periodic oscillation
    """
    if not notes:
        return []

    out = [dict(n) for n in notes]
    out.sort(key=lambda n: (_note_time(n), _note_string(n)))
    t_arr = np.asarray(f0_times, dtype=np.float64)
    hz_arr = np.asarray(f0_hz, dtype=np.float64)
    allowed_roles = set(target_roles)

    for idx, note in enumerate(out):
        role = str(note.get("role", ""))
        if role and role not in allowed_roles:
            continue
        t0 = _note_time(note)
        dur = _note_dur(note)
        t1 = t0 + dur
        midi = _note_pitch(note, open_midi)
        techs = list(note.get("techniques") or [])

        if idx > 0:
            prev = out[idx - 1]
            prev_end = _note_time(prev) + _note_dur(prev)
            gap = t0 - prev_end
            if (
                -0.02 <= gap <= 0.045
                and _note_string(prev) == _note_string(note)
                and float(note.get("attack_rise_db", 0.0)) < 1.5
            ):
                df = _note_fret(note) - _note_fret(prev)
                if 1 <= df <= 3 and "hammer_on" not in techs:
                    techs.append("hammer_on")
                elif -3 <= df <= -1 and "pull_off" not in techs:
                    techs.append("pull_off")

        if t_arr.size > 0 and hz_arr.size == t_arr.size and dur >= 0.18:
            mask = (t_arr >= t0) & (t_arr <= t1) & (hz_arr > 20.0)
            seg_t = t_arr[mask]
            seg_hz = hz_arr[mask]
            if seg_t.size >= 5:
                seg_midi = 69.0 + 12.0 * np.log2(seg_hz / 440.0)
                rel_st = seg_midi - float(midi)

                if dur >= 0.45 and seg_t.size >= 10:
                    centered = rel_st - float(np.median(rel_st))
                    ptp = float(
                        np.percentile(centered, 95) - np.percentile(centered, 5)
                    )
                    signs = np.sign(centered)
                    nonzero = signs[signs != 0]
                    crossings = int(np.sum(nonzero[1:] * nonzero[:-1] < 0))
                    span_t = max(0.1, float(seg_t[-1] - seg_t[0]))
                    est_hz = crossings / (2.0 * span_t)
                    if 0.25 <= ptp <= 1.8 and 4.0 <= est_hz <= 7.5:
                        if "vibrato" not in techs:
                            techs.append("vibrato")

                n_third = max(2, seg_t.size // 3)
                head_delta = float(
                    np.median(rel_st[n_third:]) - np.median(rel_st[:n_third])
                )
                if head_delta >= 0.8 and _note_fret(note) > 0:
                    peak_st = min(2.0, round(head_delta * 2.0) / 2.0)
                    if peak_st >= 0.5:
                        note["bend_points"] = [
                            {"t": round(t0, 4), "step": 0.0},
                            {"t": round(t0 + dur * 0.35, 4), "step": peak_st},
                            {"t": round(t1, 4), "step": peak_st},
                        ]
                        note["bend_value"] = peak_st
                        if "bend" not in techs:
                            techs.append("bend")
                        clip_note_bend(note)

                if idx + 1 < len(out):
                    nxt = out[idx + 1]
                    if (
                        _note_string(nxt) == _note_string(note)
                        and 0.0 <= (_note_time(nxt) - t1) <= 0.08
                    ):
                        tail_delta = float(
                            np.median(rel_st[-n_third:]) - np.median(rel_st[:n_third])
                        )
                        fret_diff = _note_fret(nxt) - _note_fret(note)
                        if abs(tail_delta) >= 1.2 and abs(fret_diff) >= 2:
                            if math.copysign(1.0, tail_delta) == math.copysign(
                                1.0, float(fret_diff)
                            ):
                                note["slide_to_fret"] = _note_fret(nxt)
                                if "slide" not in techs:
                                    techs.append("slide")

        if techs:
            note["techniques"] = techs

    return out


def inject_pocket_fills(
    melody_notes: list[dict[str, Any]],
    fill_candidates: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    *,
    min_rest_sec: float = 1.4,
    breathing_gap_sec: float = 0.18,
    max_fret_delta: int = 3,
    max_fret: int = 22,
) -> tuple[list[dict[str, Any]], int]:
    """Splice 1-bar bass/rhythm pocket fills into long melody rests (>= 1.4s).

    Preserves at least ``breathing_gap_sec`` (180 ms) clearance from neighboring
    melody notes and voices fill notes within ``±max_fret_delta`` frets of the
    adjacent melody box whenever a pitch-exact fingering exists.
    """
    if not melody_notes or not fill_candidates:
        return [dict(n) for n in melody_notes], 0

    melody = sorted((dict(n) for n in melody_notes), key=_note_time)
    fills = sorted((dict(n) for n in fill_candidates), key=_note_time)
    injected: list[dict[str, Any]] = []

    for idx in range(len(melody) - 1):
        left = melody[idx]
        right = melody[idx + 1]
        rest_start = _note_time(left) + _note_dur(left)
        rest_end = _note_time(right)
        if rest_end - rest_start < min_rest_sec:
            continue

        win_start = rest_start + breathing_gap_sec
        win_end = rest_end - breathing_gap_sec
        if win_end <= win_start:
            continue

        left_f = _note_fret(left)
        right_f = _note_fret(right)
        anchor_frets = [f for f in (left_f, right_f) if f > 0]
        box_center = (
            float(sum(anchor_frets) / len(anchor_frets)) if anchor_frets else 5.0
        )

        for cand in fills:
            ct = _note_time(cand)
            cd = max(0.08, _note_dur(cand))
            if ct < win_start or ct >= win_end:
                continue
            clipped_d = min(cd, win_end - ct)
            if clipped_d < 0.06:
                continue
            midi = int(cand.get("midi", _note_pitch(cand, open_midi)))
            positions = valid_guitar_positions(
                midi, open_midi=open_midi, max_fret=max_fret
            )
            if not positions:
                continue
            near = [
                (abs(f - box_center), s, f)
                for s, f in positions
                if abs(f - box_center) <= max_fret_delta
            ]
            if near:
                near.sort(key=lambda item: item[0])
                _, best_s, best_f = near[0]
            else:
                all_cands = sorted(
                    ((abs(f - box_center), s, f) for s, f in positions),
                    key=lambda item: item[0],
                )
                _, best_s, best_f = all_cands[0]

            fill_note = dict(cand)
            fill_note["t"] = round(ct, 4)
            fill_note["d"] = round(clipped_d, 4)
            fill_note["string"] = best_s
            fill_note["fret"] = best_f
            fill_note["midi"] = midi
            fill_note["role"] = "pocket_fill"
            injected.append(fill_note)

    combined = sorted(melody + injected, key=lambda n: (_note_time(n), _note_string(n)))
    combined = sanitize_same_string_intervals(combined)
    return combined, len(injected)
