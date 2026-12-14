"""Deterministic song-level motif unification and hand-physics bottleneck solver."""

from __future__ import annotations

from collections import Counter
from typing import Any

from src.ml.lead_tab_refiner import (
    STANDARD_OPEN_MIDI,
    _note_dur,
    _note_fret,
    _note_pitch,
    _note_string,
    _note_time,
    sanitize_same_string_intervals,
    valid_guitar_positions,
    viterbi_decode_fretboard,
)


def _segment_phrases(
    notes: list[dict[str, Any]],
    phrase_gap_sec: float = 0.80,
) -> list[list[int]]:
    """Group sorted note indices into phrases separated by rests >= phrase_gap_sec."""
    if not notes:
        return []
    phrases: list[list[int]] = [[0]]
    for idx in range(1, len(notes)):
        prev_end = _note_time(notes[idx - 1]) + _note_dur(notes[idx - 1])
        gap = _note_time(notes[idx]) - prev_end
        if gap >= phrase_gap_sec:
            phrases.append([idx])
        else:
            phrases[-1].append(idx)
    return phrases


def _phrase_contour_signature(
    notes: list[dict[str, Any]],
    indices: list[int],
    open_midi: list[int] | tuple[int, ...],
) -> tuple[int, ...]:
    """Return pitch-interval signature for a phrase (transposition-invariant)."""
    pitches = [_note_pitch(notes[i], open_midi) for i in indices]
    if len(pitches) < 2:
        return ()
    return tuple(pitches[j + 1] - pitches[j] for j in range(len(pitches) - 1))


def _box_center(notes: list[dict[str, Any]], indices: list[int]) -> float:
    frets = [_note_fret(notes[i]) for i in indices if _note_fret(notes[i]) > 0]
    if not frets:
        return 0.0
    frets.sort()
    return float(frets[len(frets) // 2])


def unify_song_motifs(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    *,
    max_fret: int = 22,
    min_motif_notes: int = 4,
    phrase_gap_sec: float = 0.80,
    min_box_divergence: float = 3.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Align repeated melodic/riff motifs to a consistent canonical fretboard box.

    Clusters phrases with identical MIDI pitch sequences (or identical interval
    contours of length >= ``min_motif_notes``), picks the canonical fret-box
    center from the most ergonomic/frequent instance, and re-decodes divergent
    instances via pitch-exact ``viterbi_decode_fretboard`` while preserving
    exact MIDI pitches and same-string interval invariants.
    """
    if not notes:
        return [], {"motif_clusters": 0, "phrases_unified": 0, "notes_updated": 0}

    working = [dict(n) for n in notes]
    working.sort(key=lambda n: (_note_time(n), _note_string(n)))
    phrases = _segment_phrases(working, phrase_gap_sec=phrase_gap_sec)

    clusters: dict[tuple[int, ...], list[list[int]]] = {}
    for indices in phrases:
        if len(indices) < min_motif_notes:
            continue
        pitches = tuple(_note_pitch(working[i], open_midi) for i in indices)
        clusters.setdefault(pitches, []).append(indices)

    phrases_unified = 0
    notes_updated = 0
    motif_clusters = 0

    for instances in clusters.values():
        if len(instances) < 2:
            continue
        motif_clusters += 1
        centers = [_box_center(working, inst) for inst in instances]
        bucket_counts = Counter(round(c / 2.0) * 2 for c in centers)
        canonical_bucket = sorted(
            bucket_counts.items(), key=lambda kv: (-kv[1], kv[0])
        )[0][0]
        canonical_candidates = [
            c for c in centers if round(c / 2.0) * 2 == canonical_bucket
        ]
        canonical_center = float(sum(canonical_candidates) / len(canonical_candidates))

        for inst, center in zip(instances, centers, strict=True):
            if abs(center - canonical_center) < min_box_divergence:
                continue
            sub_notes = [dict(working[i]) for i in inst]
            re_decoded = viterbi_decode_fretboard(
                sub_notes,
                open_midi=open_midi,
                max_fret=max_fret,
                preferred_fret_center=canonical_center,
            )
            if len(re_decoded) != len(inst):
                continue
            pitch_ok = all(
                _note_pitch(re_decoded[k], open_midi)
                == _note_pitch(working[inst[k]], open_midi)
                for k in range(len(inst))
            )
            if not pitch_ok:
                continue
            changed_here = 0
            for k, orig_idx in enumerate(inst):
                new_s = _note_string(re_decoded[k])
                new_f = _note_fret(re_decoded[k])
                if new_s != _note_string(working[orig_idx]) or new_f != _note_fret(
                    working[orig_idx]
                ):
                    working[orig_idx]["string"] = new_s
                    working[orig_idx]["fret"] = new_f
                    if "s" in working[orig_idx]:
                        working[orig_idx]["s"] = new_s
                    if "f" in working[orig_idx]:
                        working[orig_idx]["f"] = new_f
                    changed_here += 1
            if changed_here > 0:
                phrases_unified += 1
                notes_updated += changed_here

    working = sanitize_same_string_intervals(working)
    return working, {
        "motif_clusters": motif_clusters,
        "phrases_unified": phrases_unified,
        "notes_updated": notes_updated,
    }


def solve_hand_physics_bottlenecks(
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...] = STANDARD_OPEN_MIDI,
    *,
    max_fret: int = 22,
    max_frets_per_sec: float = 22.0,
) -> tuple[list[dict[str, Any]], int]:
    """Smooth impossible single-note fret leaps (>= max_frets_per_sec) pitch-exactly.

    For each note whose transition speed from its immediate predecessor or into
    its immediate successor exceeds ``max_frets_per_sec`` (excluding open-string
    notes at fret 0), evaluates all valid ``(string, fret)`` positions for the
    exact same MIDI pitch and selects the collision-free position that minimizes
    peak transition velocity.
    """
    if len(notes) < 2:
        return [dict(n) for n in notes], 0

    working = [dict(n) for n in notes]
    working.sort(key=lambda n: (_note_time(n), _note_string(n)))
    fixes = 0

    def _velocity(idx_a: int, fret_a: int, idx_b: int, fret_b: int) -> float:
        if fret_a == 0 or fret_b == 0:
            return 0.0
        dt = max(0.03, abs(_note_time(working[idx_b]) - _note_time(working[idx_a])))
        return abs(fret_b - fret_a) / dt

    def _peak_and_sum(idx: int) -> tuple[float, float]:
        cur_f = _note_fret(working[idx])
        if cur_f == 0:
            return 0.0, 0.0
        left_v = (
            _velocity(idx - 1, _note_fret(working[idx - 1]), idx, cur_f)
            if idx > 0
            else 0.0
        )
        right_v = (
            _velocity(idx, cur_f, idx + 1, _note_fret(working[idx + 1]))
            if idx + 1 < len(working)
            else 0.0
        )
        return max(left_v, right_v), left_v + right_v

    order = sorted(
        range(len(working)),
        key=lambda i: (-_peak_and_sum(i)[1], -_peak_and_sum(i)[0], i),
    )

    for idx in order:
        cur_f = _note_fret(working[idx])
        if cur_f == 0:
            continue
        cur_peak, _ = _peak_and_sum(idx)
        if cur_peak < max_frets_per_sec:
            continue

        pitch = _note_pitch(working[idx], open_midi)
        t_cur = _note_time(working[idx])
        chord_strings = {
            _note_string(working[j])
            for j in range(max(0, idx - 5), min(len(working), idx + 6))
            if j != idx and abs(_note_time(working[j]) - t_cur) < 0.035
        }
        best_pos: tuple[int, int] | None = None
        best_peak = cur_peak
        for cand_s, cand_f in valid_guitar_positions(
            pitch, open_midi=open_midi, max_fret=max_fret
        ):
            if cand_s in chord_strings:
                continue
            cand_left = (
                _velocity(idx - 1, _note_fret(working[idx - 1]), idx, cand_f)
                if idx > 0
                else 0.0
            )
            cand_right = (
                _velocity(idx, cand_f, idx + 1, _note_fret(working[idx + 1]))
                if idx + 1 < len(working)
                else 0.0
            )
            cand_peak = max(cand_left, cand_right)
            if cand_peak + 1e-6 < best_peak:
                best_peak = cand_peak
                best_pos = (cand_s, cand_f)

        if best_pos is not None:
            new_s, new_f = best_pos
            working[idx]["string"] = new_s
            working[idx]["fret"] = new_f
            if "s" in working[idx]:
                working[idx]["s"] = new_s
            if "f" in working[idx]:
                working[idx]["f"] = new_f
            fixes += 1

    if fixes > 0:
        working = sanitize_same_string_intervals(working)
    return working, fixes
