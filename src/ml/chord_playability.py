"""Conservative exact-pitch grip search and sustain-aware chart diagnostics."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from heapq import heappop, heappush
from itertools import combinations, groupby, product
import statistics
from typing import Any, Literal

from src.models.tuning import STANDARD_OPEN_MIDI
from src.formatting.chart_serializer import midi_to_note_name
from src.formatting.chord_shapes import (
    MOVABLE_FINGERINGS,
    OPEN_FINGERINGS,
    QUALITIES,
    chord_fingers,
    chord_name,
    with_feedback_chords,
)
from src.ml.tab_note_utils import clip_note_bend, note_fret, note_string, note_time
from src.models.chord_events import flatten_chord_notes
from src.models.playability import validate_string_intervals


def compact_voicings(
    pitches: tuple[int, ...],
    open_midi: tuple[int, ...],
    *,
    max_fret: int = 19,
    max_span: int = 3,
) -> list[tuple[tuple[int, int], ...]]:
    """Enumerate distinct-string assignments, preserving pitch multiplicity/order."""
    if len(open_midi) != 6 or max_fret < 0 or max_span < 0:
        raise ValueError("Expected six open pitches and nonnegative fret limits")
    if not 1 <= len(pitches) <= 6:
        return []
    choices = [
        [
            (s, p - opened)
            for s, opened in enumerate(open_midi)
            if 0 <= p - opened <= max_fret
        ]
        for p in pitches
    ]
    result = []

    def visit(path: tuple[tuple[int, int], ...]) -> None:
        if len(path) == len(pitches):
            result.append(path)
            return
        for sf in choices[len(path)]:
            if any(s == sf[0] for s, _ in path):
                continue
            extended = (*path, sf)
            positive = [f for _, f in extended if f > 0]
            if positive and max(positive) - min(positive) > max_span:
                continue
            visit(extended)

    visit(())
    return result


def _duration(note: dict[str, Any]) -> float:
    return float(
        note.get("sus", note.get("dur", note.get("d", note.get("duration", 0))))
    )


def _span(notes: list[dict[str, Any]]) -> int:
    positive = [note_fret(n) for n in notes if note_fret(n) > 0]
    return max(positive) - min(positive) if positive else 0


def _opened(arrangement: dict[str, Any]) -> tuple[int, ...]:
    tuning = arrangement.get("tuning", [0] * 6)
    if len(tuning) not in (4, 6):
        raise ValueError("Expected four or six tuning offsets")
    base = (28, 33, 38, 43) if len(tuning) == 4 else STANDARD_OPEN_MIDI
    return tuple(
        p + int(shift) + int(arrangement.get("capo", 0))
        for p, shift in zip(base, tuning, strict=True)
    )


def audit_sounding_grips(
    arrangement: dict[str, Any], *, start: float | None = None, end: float | None = None
) -> dict[str, Any]:
    """Flag physical conflicts at attacks, including previously ringing notes.

    A four-fret box is a screening heuristic, not a claim of human playability.
    Open strings do not contribute to the fretted-hand span.
    """
    notes = flatten_chord_notes(arrangement)
    notes.sort(key=note_time)
    opened = _opened(arrangement)
    issues = []
    times = {note_time(n) for n in notes}
    if start is not None:
        times = {t for t in times if t >= start}
        times.add(start)
    if end is not None:
        times = {t for t in times if t <= end}
    active: dict[int, dict[str, Any]] = {}
    expiries: list[tuple[float, int]] = []
    index = 0
    for t in sorted(times):
        while expiries and expiries[0][0] <= t:
            _, expired = heappop(expiries)
            del active[expired]
        while index < len(notes) and (onset := note_time(notes[index])) <= t:
            note = notes[index]
            release = onset + _duration(note)
            if onset == t or release > t:
                active[index] = note
                heappush(expiries, (release, index))
            index += 1
        rows = list(active.values())
        duplicate = len({note_string(n) for n in rows}) != len(rows)
        if _span(rows) <= 3 and not duplicate:
            continue
        pitches = tuple(opened[note_string(n)] + note_fret(n) for n in rows)
        candidates = compact_voicings(pitches, opened)
        issues.append(
            dict(
                time=t,
                note_indices=list(active),
                carried_count=sum(note_time(n) < t for n in rows),
                pitches=list(pitches),
                frets=[note_fret(n) for n in rows],
                span=_span(rows),
                duplicate_strings=duplicate,
                compact_assignments=len(candidates),
                status="revoicing_candidate"
                if candidates
                else "arrangement_review_needed",
            )
        )
    return dict(
        note_count=len(notes),
        flagged_attacks=len(issues),
        no_compact_assignment=sum(not i["compact_assignments"] for i in issues),
        issues=issues,
        qa_completed=False,
    )


def _has_technique(note: dict[str, Any]) -> bool:
    return bool(note.get("techniques")) or any(
        note.get(key)
        for key in (
            "pm",
            "vb",
            "sl",
            "bn",
            "ho",
            "po",
            "bend",
            "slideTo",
            "hammerOn",
            "pullOff",
            "harmonic",
            "mute",
            "muted",
            "dead",
            "slide_to_fret",
            "bend_value",
        )
    )


def _pinned_positions(notes: list[dict]) -> set[int]:
    pinned = {i for i, note in enumerate(notes) if _has_technique(note)}
    strings: dict[int, list[int]] = {}
    for i, note in enumerate(notes):
        strings.setdefault(note_string(note), []).append(i)
    for indices in strings.values():
        for previous, current in zip(indices, indices[1:]):
            a, b = notes[previous], notes[current]
            if (
                any(a.get(key) for key in ("sl", "slideTo", "slide_to_fret"))
                or "slide" in (a.get("techniques") or [])
                or any(b.get(key) for key in ("ho", "po", "hammerOn", "pullOff"))
                or {"hammer_on", "pull_off"}.intersection(b.get("techniques") or [])
            ):
                pinned.update((previous, current))
    return pinned


def _compact_across_attacks(
    notes: list[dict],
    indices: list[int],
    pinned: set[int],
    opened: tuple[int, ...],
    layers: set[str | None],
    time: float,
) -> dict[int, tuple[int, int]] | None:
    def sounds(note: dict, point: float) -> bool:
        onset = note_time(note)
        return onset == point or onset < point < onset + _duration(note)

    start = min(note_time(notes[i]) for i in indices)
    end = max(note_time(notes[i]) + _duration(notes[i]) for i in indices)
    candidates = [
        i
        for i, note in enumerate(notes)
        if note_time(note) <= max(end, time)
        and (note_time(note) >= start or sounds(note, start))
        and i not in pinned
        and note.get("layer") in layers
    ]
    if len(candidates) > 10 or set(candidates) <= set(indices):
        return None

    first = min(note_time(notes[i]) for i in candidates)
    last = max(
        max(note_time(notes[i]) + _duration(notes[i]), note_time(notes[i]))
        for i in candidates
    )
    overlapping = [
        i
        for i, note in enumerate(notes)
        if note_time(note) <= last and (note_time(note) >= first or sounds(note, first))
    ]
    probes = sorted(
        {
            time,
            *(note_time(notes[i]) for i in overlapping if note_time(notes[i]) >= first),
        }
    )
    positions = {i: (note_string(notes[i]), note_fret(notes[i])) for i in overlapping}
    playable: dict[int, list[tuple[int, int]]] = {}
    for i in candidates:
        string, fret = positions[i]
        pitch = opened[string] + fret
        playable[i] = [
            (s, pitch - opening)
            for s, opening in enumerate(opened)
            if 0 <= pitch - opening <= 19
        ]
        if not playable[i]:
            return None

    constraints: dict[int, list[tuple[list[int], int]]] = {}
    candidate_ids = set(candidates)
    for point in probes:
        sounding = [i for i in overlapping if sounds(notes[i], point)]
        if not candidate_ids.intersection(sounding):
            continue
        limit = 3 if point == time else max(3, _span([notes[i] for i in sounding]))
        for i in candidate_ids.intersection(sounding):
            constraints.setdefault(i, []).append((sounding, limit))

    ordered = sorted(
        candidates, key=lambda i: (len(playable[i]), -len(constraints[i]), i)
    )
    assigned = {i: sf for i, sf in positions.items() if i not in candidate_ids}
    best: dict[int, tuple[int, int]] | None = None
    best_cost = (float("inf"), float("inf"))
    visits_left = 10000

    def visit(depth: int, cost: tuple[int, int]) -> None:
        nonlocal best, best_cost, visits_left
        if visits_left <= 0 or cost >= best_cost:
            return
        visits_left -= 1
        if depth == len(ordered):
            best_cost = cost
            best = {i: assigned[i] for i in candidates}
            return
        i = ordered[depth]
        old_string, old_fret = positions[i]
        for s, f in sorted(
            playable[i], key=lambda sf: (abs(sf[1] - old_fret), sf[0] != old_string, sf)
        ):
            assigned[i] = (s, f)
            for indices_at_time, limit in constraints[i]:
                current = [assigned[j] for j in indices_at_time if j in assigned]
                frets = [fret for _, fret in current if fret > 0]
                if len({string for string, _ in current}) != len(current) or (
                    frets and max(frets) - min(frets) > limit
                ):
                    break
            else:
                visit(
                    depth + 1,
                    (cost[0] + abs(f - old_fret), cost[1] + (s != old_string)),
                )
            del assigned[i]

    visit(0, (0, 0))
    return best


def diagnose_note_pitch_conflicts(
    notes: list[dict[str, Any]],
    opened: tuple[int, ...] | list[int],
    *,
    capo: int = 0,
    arrangement: str = "lead",
) -> list[dict[str, Any]]:
    """Return structured event-level diagnostics for any declared vs. string/fret pitch conflicts."""
    open_tuple = tuple(int(p) for p in opened)
    conflicts: list[dict[str, Any]] = []
    for idx, n in enumerate(notes):
        s_val = note_string(n)
        f_val = note_fret(n)
        derived = int(open_tuple[s_val]) + int(f_val)
        declared = {
            k: int(n[k])
            for k in ("expectedMidi", "midi", "pitch")
            if k in n and n[k] is not None
        }
        mismatched = {k: v for k, v in declared.items() if v != derived}
        if mismatched:
            conflicts.append(
                {
                    "arrangement": arrangement,
                    "index": idx,
                    "time": round(note_time(n), 4),
                    "string": s_val,
                    "fret": f_val,
                    "effective_open_midi": list(open_tuple),
                    "capo": int(capo),
                    "derived_pitch": derived,
                    "declared_pitches": declared,
                    "mismatched_fields": mismatched,
                    "layer": n.get("layer"),
                    "source": n.get("source") or n.get("origin"),
                }
            )
    return conflicts


def _compact_notes(
    original: list[dict], opened: tuple[int, ...], scope: Literal["loop", "guitar"]
) -> tuple[list[dict], list[dict], list[dict]]:
    if scope not in ("loop", "guitar"):
        raise ValueError(f"Unknown grip scope: {scope}")
    notes = deepcopy(original)
    pinned = _pinned_positions(notes)
    layers: set[str | None] = {"loop_build_rhythm"}
    if scope == "guitar":
        layers.update({None, "lead_foreground", "loop_build_bass"})
    conflicts = diagnose_note_pitch_conflicts(notes, opened, arrangement=scope)
    if conflicts:
        first = conflicts[0]
        raise ValueError(
            "Explicit note pitch disagrees with tuning/string/fret "
            f"(scope={first['arrangement']}, index={first['index']}, "
            f"t={first['time']}s, string={first['string']}, fret={first['fret']}, "
            f"derived_pitch={first['derived_pitch']}, declared={first['declared_pitches']}, "
            f"open_midi={first['effective_open_midi']}, layer={first['layer']}, "
            f"source={first['source']})"
        )
    decisions: list[dict[str, Any]] = []
    attack_groups = groupby(range(len(notes)), key=lambda i: note_time(notes[i]))
    ringing: list[int] = []
    for t, indices_iter in attack_groups:
        indices = list(indices_iter)
        if scope == "guitar":
            ringing = [
                i for i in ringing if t < note_time(notes[i]) + _duration(notes[i])
            ] + indices
            indices = ringing
        group = [notes[i] for i in indices]
        if len(group) < 2 or _span(group) <= 3:
            continue
        decision: dict[str, Any] = dict(time=t, before_span=_span(group))
        decisions.append(decision)
        if any(n.get("layer") not in layers for n in group):
            decision["status"] = "protected_layer"
            continue
        if scope == "loop" and any(i in pinned for i in indices):
            decision["status"] = "protected_technique"
            continue
        pitches = tuple(opened[note_string(n)] + note_fret(n) for n in group)
        candidates = compact_voicings(pitches, opened)
        decision["compact_assignments"] = len(candidates)
        original_positions = tuple((note_string(n), note_fret(n)) for n in group)
        eligible = [
            sf
            for sf in candidates
            if all(
                i not in pinned or sf[j] == original_positions[j]
                for j, i in enumerate(indices)
            )
        ]
        if candidates and not eligible:
            decision["status"] = "protected_technique"
            continue
        start = min(note_time(n) for n in group)
        end = max(note_time(n) + _duration(n) for n in group)
        selected_indices = set(indices)
        outside = [
            n
            for i, n in enumerate(notes)
            if i not in selected_indices
            and note_time(n) < end
            and (note_time(n) >= start or note_time(n) + _duration(n) > start)
        ]

        def updated(sf: tuple[tuple[int, int], ...]) -> list[dict]:
            return [dict(n, string=s, s=s, fret=f, f=f) for n, (s, f) in zip(group, sf)]

        def safe(sf: tuple[tuple[int, int], ...]) -> bool:
            trial = outside + updated(sf)
            for point in {
                *(note_time(n) for n in group),
                *(note_time(n) for n in outside if note_time(n) >= start),
            }:
                sounding = [
                    n
                    for n in trial
                    if note_time(n) <= point < note_time(n) + _duration(n)
                    or note_time(n) == point
                ]
                if _span(sounding) > 3 or len(
                    {note_string(n) for n in sounding}
                ) != len(sounding):
                    return False
            return True

        safe_candidates = [sf for sf in eligible if safe(sf)]
        if not safe_candidates:
            if (
                scope == "guitar"
                and eligible
                and (
                    coordinated := _compact_across_attacks(
                        notes, indices, pinned, opened, layers, t
                    )
                )
            ):
                for i, (s, f) in coordinated.items():
                    notes[i].update(string=s, s=s, fret=f, f=f)
                decision.update(
                    status="revoiced_across_attacks", after_span=_span(group)
                )
                continue
            decision["status"] = (
                "overlap_review_needed" if candidates else "arrangement_review_needed"
            )
            continue

        def cost(sf: tuple[tuple[int, int], ...]) -> tuple:
            return (
                sum(abs(f - note_fret(n)) for n, (_, f) in zip(group, sf)),
                sum(s != note_string(n) for n, (s, _) in zip(group, sf)),
                sf,
            )

        selected = min(safe_candidates, key=cost)
        decision["status"] = "revoiced"
        decision["after_span"] = _span(updated(selected))
        for i, new in zip(indices, updated(selected)):
            notes[i] = new
    edits = [
        dict(
            time=note_time(old),
            before=[note_string(old), note_fret(old)],
            after=[note_string(new), note_fret(new)],
        )
        for old, new in zip(original, notes, strict=True)
        if (note_string(old), note_fret(old)) != (note_string(new), note_fret(new))
    ]
    return notes, edits, decisions


def compact_guitar_notes(
    notes: list[dict], open_midi: tuple[int, ...]
) -> tuple[list[dict], dict]:
    """Apply the exact guitar pass before generating charts and companion exports."""
    ordered = sorted(notes, key=lambda n: (note_time(n), note_string(n)))
    compact, edits, decisions = _compact_notes(ordered, open_midi, "guitar")
    return sorted(compact, key=lambda n: (note_time(n), note_string(n))), {
        "edits": edits,
        "decisions": decisions,
    }


def revoice_loop_grips(
    arrangement: dict[str, Any], *, scope: Literal["loop", "guitar"] = "loop"
) -> tuple[dict, dict]:
    """Compact a packaged arrangement and reconcile all difficulty tiers."""
    ordered_flat = sorted(
        flatten_chord_notes(arrangement),
        key=lambda n: (note_time(n), note_string(n)),
    )
    notes, edits, decisions = _compact_notes(ordered_flat, _opened(arrangement), scope)
    result = deepcopy(arrangement)
    if edits:
        mapping = {(e["time"], *e["before"]): e["after"] for e in edits}
        for level in result.get("levels", []):
            for n in level.get("notes", []):
                sf = mapping.get((note_time(n), note_string(n), note_fret(n)))
                if sf:
                    n.update(string=sf[0], s=sf[0], fret=sf[1], f=sf[1])
        from src.ml.lead_tab_refiner import generate_fret_hand_anchors

        result.update(
            notes=notes,
            chords=[],
            templates=[],
            anchors=generate_fret_hand_anchors(notes),
            qa_audit=dict(
                completed=False,
                status="pending_review",
                scope=f"Pitch-preserving {scope} grip preview",
            ),
        )
        result = with_feedback_chords(result)
    return result, dict(
        before=audit_sounding_grips(arrangement),
        after=audit_sounding_grips(result),
        edits=edits,
        decisions=decisions,
        scope=scope,
    )


_LEFT_HAND_TECH_KEYS = (
    "vb",
    "sl",
    "bn",
    "bnv",
    "ho",
    "po",
    "hm",
    "hp",
    "tp",
    "tr",
    "bend",
    "slideTo",
    "hammerOn",
    "pullOff",
    "harmonic",
    "tap",
    "slide_to_fret",
    "bend_value",
    "bend_points",
)
_LEFT_HAND_TECH_NAMES = frozenset(
    {
        "bend",
        "slide",
        "hammer_on",
        "pull_off",
        "vibrato",
        "harmonic",
        "harmonic_pinch",
        "tap",
        "tremolo",
    }
)


def _left_hand_pinned(notes: list[dict[str, Any]]) -> set[int]:
    pinned = {
        i
        for i, note in enumerate(notes)
        if note.get("_studio_locked")
        or any(note.get(k) for k in _LEFT_HAND_TECH_KEYS)
        or bool(_LEFT_HAND_TECH_NAMES.intersection(note.get("techniques") or ()))
    }
    strings: dict[int, list[int]] = {}
    for i, note in enumerate(notes):
        strings.setdefault(note_string(note), []).append(i)
    for indices in strings.values():
        for previous, current in zip(indices, indices[1:]):
            a, b = notes[previous], notes[current]
            if (
                any(a.get(k) for k in ("sl", "slideTo", "slide_to_fret"))
                or "slide" in (a.get("techniques") or ())
                or any(b.get(k) for k in ("ho", "po", "hammerOn", "pullOff"))
                or {"hammer_on", "pull_off"}.intersection(b.get("techniques") or ())
            ):
                pinned.update((previous, current))
    return pinned


def _is_movable_canonical(frets_6: tuple[int, ...]) -> bool:
    pos = [f for f in frets_6 if f > 0]
    if not pos or any(f == 0 for f in frets_6):
        return False
    for base in range(1, 20):
        for shape, _ in MOVABLE_FINGERINGS:
            if frets_6 == tuple(f + base if f >= 0 else -1 for f in shape):
                return True
    return False


def _idiom_voicing_cost(
    frets_6: tuple[int, ...],
    opened: tuple[int, ...],
    local_anchor: float,
    song_vocab: Counter[tuple[int, ...]],
) -> float:
    active = [(s, f) for s, f in enumerate(frets_6) if f >= 0]
    if not active:
        return 0.0
    pitches = [opened[s] + f for s, f in active]
    pos = [f for _, f in active if f > 0]
    span = (max(pos) - min(pos)) if pos else 0
    cost = 0.85 * span
    for p_low, p_high in zip(pitches, pitches[1:]):
        if p_low >= p_high:
            cost += 12.0
    if frets_6 in OPEN_FINGERINGS:
        if local_anchor <= 4.0:
            cost -= 5.5
        elif local_anchor <= 6.5:
            cost -= 3.8
        else:
            cost -= 2.5
    elif _is_movable_canonical(frets_6):
        cost -= 3.5
    elif not pos:
        cost -= 2.2
    else:
        fingers = chord_fingers(list(frets_6))
        if pos and all(fingers[s] >= 1 for s, f in active if f > 0):
            cost -= 1.5
        elif len(pos) <= 4 and span <= 3:
            cost -= 0.5
        elif len(pos) >= 5:
            cost += 4.0
    open_strings = [s for s, f in active if f == 0]
    fretted_strings = [s for s, f in active if f > 0]
    if open_strings and pos and max(pos) >= 6:
        is_low_e_drone = (
            open_strings == [0]
            and min(fretted_strings) == 1
            and span <= 2
            and local_anchor >= 6.5
        )
        if max(open_strings) > min(fretted_strings):
            cost += 9.5
        elif not is_low_e_drone:
            cost += 4.0
    is_canonical_barre = _is_movable_canonical(frets_6)
    is_drop_power = (
        len(active) == 2
        and active[0][0] == 0
        and active[1][0] == 1
        and active[0][1] == active[1][1]
        and (opened[1] - opened[0] == 7)
        and local_anchor >= 7.5
    )
    if not is_drop_power and not (is_canonical_barre and local_anchor >= 7.5):
        for s, f in active:
            if s in (0, 1) and f >= 10:
                if len(active) >= 3 and span <= 2 and local_anchor >= 8.0:
                    continue
                cost += 3.5
            elif s == 0 and f >= 8 and local_anchor < 7.5:
                cost += 1.5
    gaps = active[-1][0] - active[0][0] + 1 - len(active)
    if len(active) >= 3:
        cost += 1.1 * gaps
    elif len(active) == 2:
        semis = abs(pitches[1] - pitches[0])
        if semis < 12:
            cost += 1.6 * gaps
        elif semis == 12:
            cost += 0.0 if gaps == 1 else 1.2 * abs(gaps - 1)
        else:
            cost += 0.0 if gaps <= 2 else 1.0 * (gaps - 2)
    if pos:
        grip_center = float(statistics.median(pos))
        cost += 0.42 * abs(grip_center - local_anchor)
    if song_vocab.get(frets_6, 0) >= 3:
        cost -= 2.0
    return cost


def _group_chord_clusters(notes: list[dict[str, Any]]) -> list[list[int]]:
    clusters: list[list[int]] = []
    idx = 0
    while idx < len(notes):
        group = [idx]
        start = note_time(notes[idx])
        strings = {note_string(notes[idx])}
        layer = notes[idx].get("layer")
        idx += 1
        while idx < len(notes):
            cand = notes[idx]
            s = note_string(cand)
            if (
                note_time(cand) - start > 0.080
                or s in strings
                or cand.get("layer") != layer
                or min(note_time(notes[i]) + _duration(notes[i]) for i in group)
                <= note_time(cand)
            ):
                break
            group.append(idx)
            strings.add(s)
            idx += 1
        if len(group) >= 2 and layer != "vocal_to_guitar":
            clusters.append(group)
    return clusters


def _primary_root_pc(pcs: frozenset[int], bass_pc: int) -> int | None:
    matches: list[tuple[tuple[bool, bool, int], int]] = []
    for root in sorted(pcs):
        intervals = {(p - root) % 12 for p in pcs}
        for rank, (_, required) in enumerate(QUALITIES):
            full = intervals == set(required)
            omitted = (
                7 in required
                and (3 in required or 4 in required)
                and intervals == set(required) - {7}
            )
            if full or omitted:
                matches.append(((not full, root != bass_pc, rank), root))
    return min(matches)[1] if matches else None


def _enumerate_harmony_grips(
    target_pcs: frozenset[int],
    opened: tuple[int, ...],
    max_fret: int,
) -> list[tuple[int, ...]]:
    candidates: set[tuple[int, ...]] = set()
    for frets_6 in OPEN_FINGERINGS:
        if any(f > max_fret for f in frets_6 if f >= 0):
            continue
        pcs = frozenset(opened[s] + f for s, f in enumerate(frets_6) if f >= 0)
        if frozenset(p % 12 for p in pcs) == target_pcs:
            candidates.add(frets_6)
    for base in range(1, max(1, min(15, max_fret - 1))):
        for shape, _ in MOVABLE_FINGERINGS:
            shifted_6 = tuple(f + base if f >= 0 else -1 for f in shape)
            if any(f > max_fret for f in shifted_6 if f >= 0):
                continue
            pcs = frozenset(
                (opened[s] + f) % 12 for s, f in enumerate(shifted_6) if f >= 0
            )
            if pcs == target_pcs:
                candidates.add(shifted_6)
    for start in range(0, max(1, min(14, max_fret - 1))):
        low = 0 if start == 0 else start
        high = min(max_fret, 3 if start == 0 else start + 2)
        options = [
            [-1, *(f for f in range(low, high + 1) if (op + f) % 12 in target_pcs)]
            for op in opened
        ]
        for cand_6 in product(*options):
            active = [(s, f) for s, f in enumerate(cand_6) if f >= 0]
            if len(active) < min(len(target_pcs), 3):
                continue
            gaps = active[-1][0] - active[0][0] + 1 - len(active)
            if gaps > 1:
                continue
            pitches = [opened[s] + f for s, f in active]
            if any(a >= b for a, b in zip(pitches, pitches[1:])):
                continue
            if frozenset(p % 12 for p in pitches) != target_pcs:
                continue
            pos = [f for _, f in active if f > 0]
            if len(pos) >= 5:
                fingers = chord_fingers(list(cand_6))
                if any(f > 0 and fg < 1 for f, fg in zip(cand_6, fingers)):
                    continue
            candidates.add(cand_6)
    return sorted(candidates)


def _clamp_same_string_overlaps(notes: list[dict[str, Any]]) -> None:
    notes.sort(key=lambda n: (note_time(n), note_string(n), note_fret(n)))
    by_string: dict[int, dict[str, Any]] = {}
    for cur in notes:
        s = note_string(cur)
        prev = by_string.get(s)
        if prev is not None:
            t_prev = note_time(prev)
            t_cur = note_time(cur)
            if t_prev + _duration(prev) > t_cur - 1e-4:
                new_d = round(max(0.001, t_cur - t_prev - 0.001), 4)
                for k in ("sus", "d", "dur", "duration"):
                    if k in prev:
                        prev[k] = new_d
                clip_note_bend(prev)
        by_string[s] = cur


def _common_shape(shape: tuple[int, ...], opened: tuple[int, ...]) -> bool:
    """Match open and movable shapes only on standard intervals, including capo."""
    if tuple(x - opened[0] for x in opened) != (0, 5, 10, 15, 19, 24):
        return False
    if shape not in OPEN_FINGERINGS and not _is_movable_canonical(shape):
        return False
    pitches = [o + f for o, f in zip(opened, shape) if f >= 0]
    pcs = {p % 12 for p in pitches}
    return any(
        tuple(sorted((pc - root) % 12 for pc in pcs))
        in {(0, 4, 7), (0, 3, 7), (0, 2, 7), (0, 5, 7), (0, 4, 7, 10)}
        for root in pcs
    )


def revoice_natural_guitar_chords(
    arrangement: dict[str, Any],
    *,
    allow_cluster_simplification: bool = True,
    prefer_common: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Revoice chords to natural guitar grips and simplify impossible clusters.

    Preserves exact pitches whenever a playable natural voicing exists, and
    simplifies physically impossible (>=3-note, >3-fret) clusters by dropping
    redundant octave doublings or selecting an idiomatic same-harmony guitar grip.
    """
    opened = _opened(arrangement)
    capo = int(arrangement.get("capo", 0))
    max_fret = min(19, max(12, 24 - capo))
    ordered_flat = sorted(
        flatten_chord_notes(arrangement),
        key=lambda n: (note_time(n), note_string(n), note_fret(n)),
    )
    tagged_orig = [dict(n, _orig_idx=i) for i, n in enumerate(ordered_flat)]
    notes, _, compact_decisions = _compact_notes(tagged_orig, opened, "guitar")
    notes.sort(key=lambda n: (note_time(n), note_string(n), note_fret(n)))

    non_cluster_idxs = set(range(len(notes))) - {
        i for idxs in _group_chord_clusters(notes) for i in idxs
    }
    song_pos_frets = [
        note_fret(notes[i]) for i in non_cluster_idxs if note_fret(notes[i]) > 0
    ]
    if not song_pos_frets:
        for idxs in _group_chord_clusters(notes):
            grp = [notes[j] for j in idxs]
            if _span(grp) > 3:
                continue
            grp_pitches = [opened[note_string(m)] + note_fret(m) for m in grp]
            if any(a >= b for a, b in zip(grp_pitches, grp_pitches[1:])):
                continue
            grp_pos = [note_fret(m) for m in grp if note_fret(m) > 0]
            if any(note_fret(m) == 0 for m in grp) and grp_pos and max(grp_pos) >= 6:
                continue
            song_pos_frets.extend(grp_pos)
    global_anchor = float(statistics.median(song_pos_frets)) if song_pos_frets else 3.0

    song_vocab: Counter[tuple[int, ...]] = Counter()
    for idxs in _group_chord_clusters(notes):
        f6 = [-1] * 6
        for i in idxs:
            f6[note_string(notes[i])] = note_fret(notes[i])
        pos = [f for f in f6 if f > 0]
        if not pos or max(pos) - min(pos) <= 3:
            song_vocab[tuple(f6)] += 1

    pinned = _left_hand_pinned(notes)
    idiomatic_revoiced = 0

    for idxs in _group_chord_clusters(notes):
        group = [notes[i] for i in idxs]
        cur_f6 = [-1] * 6
        for n in group:
            cur_f6[note_string(n)] = note_fret(n)
        cur_t6 = tuple(cur_f6)
        start = min(note_time(n) for n in group)
        end = max(note_time(n) + _duration(n) for n in group)
        selected_set = set(idxs)
        nearby_frets = [
            note_fret(n)
            for j, n in enumerate(notes)
            if j not in selected_set
            and start - 1.8 <= note_time(n) <= end + 1.8
            and note_fret(n) > 0
        ]
        local_anchor = (
            float(statistics.median(nearby_frets)) if nearby_frets else global_anchor
        )
        pitches = tuple(opened[note_string(n)] + note_fret(n) for n in group)
        cands = compact_voicings(pitches, opened, max_fret=max_fret, max_span=3)
        if not cands:
            continue
        orig_positions = tuple((note_string(n), note_fret(n)) for n in group)
        eligible = [
            sf
            for sf in cands
            if all(
                i not in pinned or sf[k] == orig_positions[k]
                for k, i in enumerate(idxs)
            )
        ]
        if not eligible:
            continue
        outside = [
            n
            for j, n in enumerate(notes)
            if j not in selected_set
            and note_time(n) < end - 1e-4
            and max(note_time(n) + _duration(n), note_time(n) + 1e-4) > start + 1e-4
        ]
        probes = {
            *(note_time(n) for n in group),
            *(note_time(n) for n in outside if note_time(n) >= start),
        }
        cur_slice_spans = {
            pt: _span(
                [
                    n
                    for n in outside + group
                    if note_time(n) <= pt < note_time(n) + _duration(n)
                    or note_time(n) == pt
                ]
            )
            for pt in probes
        }

        def safe_exact(sf: tuple[tuple[int, int], ...]) -> bool:
            updated = [
                dict(n, string=s, s=s, fret=f, f=f) for n, (s, f) in zip(group, sf)
            ]
            trial = outside + updated
            for pt in probes:
                sounding = [
                    n
                    for n in trial
                    if note_time(n) <= pt < note_time(n) + _duration(n)
                    or note_time(n) == pt
                ]
                if len({note_string(n) for n in sounding}) != len(sounding):
                    return False
                if _span(sounding) > max(3, cur_slice_spans[pt]):
                    return False
            return True

        safe_cands = [sf for sf in eligible if safe_exact(sf)]
        if not safe_cands:
            continue
        cur_cost = _idiom_voicing_cost(cur_t6, opened, local_anchor, song_vocab)

        def score_sf(sf: tuple[tuple[int, int], ...]) -> tuple[float, int, Any]:
            f6 = [-1] * 6
            for s, f in sf:
                f6[s] = f
            move_dist = sum(abs(f - note_fret(n)) for n, (_, f) in zip(group, sf))
            return (
                _idiom_voicing_cost(tuple(f6), opened, local_anchor, song_vocab),
                move_dist,
                sf,
            )

        best_cost, _, best_sf = min(score_sf(sf) for sf in safe_cands)
        promote_common = False
        if prefer_common and not _common_shape(cur_t6, opened):
            for cost, _, sf in sorted(score_sf(sf) for sf in safe_cands):
                candidate = dict(sf)
                shape = tuple(candidate.get(i, -1) for i in range(6))
                if cost >= cur_cost or not _common_shape(shape, opened):
                    continue
                held = [f for f in shape if f > 0]
                if held and abs(statistics.median(held) - local_anchor) > 4.5:
                    continue
                best_cost, best_sf = cost, sf
                promote_common = True
                break
        cur_pitches_by_s = [opened[s] + f for s, f in enumerate(cur_t6) if f >= 0]
        has_crossed = any(
            a >= b for a, b in zip(cur_pitches_by_s, cur_pitches_by_s[1:])
        )
        cur_active = [(s, f) for s, f in enumerate(cur_t6) if f >= 0]
        cur_pos = [f for _, f in cur_active if f > 0]
        cur_open = [s for s, f in cur_active if f == 0]
        cur_gaps = cur_active[-1][0] - cur_active[0][0] + 1 - len(cur_active)
        has_high_open = bool(cur_open and cur_pos and max(cur_pos) >= 6)
        is_muddy_fourth_dyad = (
            len(cur_active) == 2
            and cur_active[0][0] == 0
            and cur_active[1][0] == 1
            and cur_active[0][1] == cur_active[1][1] >= 10
            and (opened[1] - opened[0] != 7)
        )
        already_clean_in_box = (
            _span(group) <= 3
            and not has_crossed
            and not has_high_open
            and not is_muddy_fourth_dyad
            and cur_gaps <= (1 if len(cur_active) >= 3 else 2)
            and (
                not cur_pos
                or abs(float(statistics.median(cur_pos)) - local_anchor) <= 4.5
            )
            and (
                len(cur_pos) <= 4
                or all(
                    fg >= 1
                    for f, fg in zip(cur_t6, chord_fingers(list(cur_t6)))
                    if f > 0
                )
            )
        )
        if best_sf != orig_positions and (
            promote_common
            or (
                not already_clean_in_box
                and (cur_cost - best_cost >= 2.2 or _span(group) > 3 or has_crossed)
            )
        ):
            for i, (s, f) in zip(idxs, best_sf):
                notes[i].update(string=s, s=s, fret=f, f=f)
            new_f6 = [-1] * 6
            for s, f in best_sf:
                new_f6[s] = f
            song_vocab[tuple(new_f6)] += 1
            idiomatic_revoiced += 1

    cluster_replacements: dict[float, list[dict[str, Any]]] = {}
    simplified_clusters: list[dict[str, Any]] = []
    pending_cluster_reviews: list[dict[str, Any]] = []
    notes.sort(key=lambda n: (note_time(n), note_string(n), note_fret(n)))
    pinned = _left_hand_pinned(notes)
    to_remove: set[int] = set()
    to_add: list[dict[str, Any]] = []

    for idxs in _group_chord_clusters(notes):
        group = [notes[i] for i in idxs]
        t0 = note_time(group[0])
        if (
            len(group) < 3
            or any(note_time(n) != t0 for n in group)
            or any(i in pinned for i in idxs)
        ):
            continue
        pitches_raw = tuple(opened[note_string(n)] + note_fret(n) for n in group)
        if _span(group) <= 3 and compact_voicings(
            pitches_raw, opened, max_fret=max_fret, max_span=3
        ):
            continue
        if compact_voicings(pitches_raw, opened, max_fret=max_fret, max_span=3):
            continue

        unique_pitches = sorted(set(pitches_raw))
        target_pcs = frozenset(p % 12 for p in unique_pitches)
        bass_pc = unique_pitches[0] % 12
        top_pitch = unique_pitches[-1]
        orig_mean = float(statistics.mean(unique_pitches))
        selected_set = set(idxs)
        sus_val = round(float(statistics.median(_duration(n) for n in group)), 4)
        end = t0 + sus_val
        nearby_frets = [
            note_fret(n)
            for j, n in enumerate(notes)
            if j not in selected_set
            and j not in to_remove
            and t0 - 1.8 <= note_time(n) <= end + 1.8
            and note_fret(n) > 0
        ]
        local_anchor = (
            float(statistics.median(nearby_frets)) if nearby_frets else global_anchor
        )
        outside = [
            n
            for j, n in enumerate(notes)
            if j not in selected_set
            and j not in to_remove
            and note_time(n) < end - 1e-4
            and max(note_time(n) + _duration(n), note_time(n) + 1e-4) > t0 + 1e-4
        ] + [
            n
            for n in to_add
            if note_time(n) < end - 1e-4
            and max(note_time(n) + _duration(n), note_time(n) + 1e-4) > t0 + 1e-4
        ]
        occupied_strings = {note_string(n) for n in outside}

        chosen_f6: tuple[int, ...] | None = None
        mode_used = ""

        if len(unique_pitches) > len(target_pcs) and len(unique_pitches) >= 4:
            drop_counts = (1, 2) if len(unique_pitches) >= 6 else (1,)
            subset_choices: list[tuple[float, tuple[int, ...]]] = []
            for k_drop in drop_counts:
                for sub in combinations(unique_pitches, len(unique_pitches) - k_drop):
                    if (
                        frozenset(p % 12 for p in sub) != target_pcs
                        or sub[0] % 12 != bass_pc
                        or sub[-1] != top_pitch
                    ):
                        continue
                    for sf in compact_voicings(
                        sub, opened, max_fret=max_fret, max_span=3
                    ):
                        if any(s in occupied_strings for s, _ in sf):
                            continue
                        f6 = [-1] * 6
                        for s, f in sf:
                            f6[s] = f
                        t_f6 = tuple(f6)
                        pos_f6 = [f for f in f6 if f > 0]
                        if len(pos_f6) >= 5:
                            fingers = chord_fingers(f6)
                            if any(f > 0 and fg < 1 for f, fg in zip(f6, fingers)):
                                continue
                        cand_pitches = [
                            opened[s] + f for s, f in enumerate(f6) if f >= 0
                        ]
                        if any(a >= b for a, b in zip(cand_pitches, cand_pitches[1:])):
                            continue
                        subset_choices.append(
                            (
                                _idiom_voicing_cost(
                                    t_f6, opened, local_anchor, song_vocab
                                ),
                                t_f6,
                            )
                        )
                if subset_choices:
                    break
            if subset_choices:
                _, chosen_f6 = min(subset_choices)
                mode_used = "drop_octave_doubling"

        if chosen_f6 is None and "+" not in chord_name(unique_pitches):
            root_pc = _primary_root_pc(target_pcs, bass_pc)
            grip_sets = [target_pcs]
            if root_pc is not None and len(target_pcs) >= 4:
                fifth_pc = (root_pc + 7) % 12
                if fifth_pc in target_pcs and fifth_pc != bass_pc:
                    grip_sets.append(target_pcs - {fifth_pc})
            harmony_choices: list[tuple[float, tuple[int, ...]]] = []
            for pcs_cand in grip_sets:
                for t_f6 in _enumerate_harmony_grips(pcs_cand, opened, max_fret):
                    if any(s in occupied_strings for s, f in enumerate(t_f6) if f >= 0):
                        continue
                    cand_pitches = [opened[s] + f for s, f in enumerate(t_f6) if f >= 0]
                    cand_bass_pc = cand_pitches[0] % 12
                    bass_pen = 0.0 if cand_bass_pc in {bass_pc, root_pc} else 3.0
                    reg_pen = 0.30 * abs(cand_pitches[-1] - top_pitch) + 0.20 * abs(
                        float(statistics.mean(cand_pitches)) - orig_mean
                    )
                    harmony_choices.append(
                        (
                            _idiom_voicing_cost(t_f6, opened, local_anchor, song_vocab)
                            + bass_pen
                            + reg_pen,
                            t_f6,
                        )
                    )
                if harmony_choices:
                    break
            if harmony_choices:
                _, chosen_f6 = min(harmony_choices)
                mode_used = "standard_harmony_voicing"

        if chosen_f6 is not None:
            before_f6 = [-1] * 6
            for n in group:
                before_f6[note_string(n)] = note_fret(n)
            after_pitches = [
                int(opened[s]) + int(f) for s, f in enumerate(chosen_f6) if f >= 0
            ]
            cluster_entry = {
                "time": round(t0, 4),
                "mode": mode_used,
                "before_frets": before_f6,
                "after_frets": list(chosen_f6),
                "before_pitches": [int(p) for p in pitches_raw],
                "after_pitches": after_pitches,
                "before_name": chord_name(list(pitches_raw)),
                "after_name": chord_name(after_pitches),
            }
            if not allow_cluster_simplification:
                pending_cluster_reviews.append(cluster_entry)
                continue

            template_note = group[0]
            layer_val = template_note.get("layer")
            all_pm = all(
                n.get("pm") or "palm_mute" in (n.get("techniques") or ()) for n in group
            )
            built_notes: list[dict[str, Any]] = []
            for s, f in enumerate(chosen_f6):
                if f < 0:
                    continue
                midi_val = int(opened[s]) + int(f)
                new_n: dict[str, Any] = {
                    "string": s,
                    "fret": f,
                    "time": round(t0, 4),
                    "sus": sus_val,
                    "expectedMidi": midi_val,
                    "noteName": midi_to_note_name(midi_val),
                    "t": round(t0, 4),
                    "s": s,
                    "f": f,
                }
                if layer_val is not None:
                    new_n["layer"] = layer_val
                if all_pm:
                    new_n["techniques"] = ["palm_mute"]
                    new_n["pm"] = True
                built_notes.append(new_n)
            to_remove.update(idxs)
            to_add.extend(built_notes)
            cluster_replacements[round(t0, 4)] = built_notes
            song_vocab[chosen_f6] += 1
            simplified_clusters.append(cluster_entry)

    if allow_cluster_simplification and to_remove:
        notes = [n for j, n in enumerate(notes) if j not in to_remove] + to_add

    exact_edits: list[dict[str, Any]] = []
    exact_move_map: dict[tuple[float, int, int], tuple[int, int]] = {}
    for n in notes:
        orig_idx = n.pop("_orig_idx", None)
        if orig_idx is None:
            continue
        old = ordered_flat[orig_idx]
        old_sf = (note_string(old), note_fret(old))
        new_sf = (note_string(n), note_fret(n))
        if old_sf != new_sf:
            t_key = round(note_time(old), 4)
            exact_move_map[(t_key, old_sf[0], old_sf[1])] = new_sf
            exact_edits.append(
                {"time": t_key, "before": list(old_sf), "after": list(new_sf)}
            )

    _clamp_same_string_overlaps(notes)
    validate_string_intervals(notes)

    result = deepcopy(arrangement)
    for level in result.get("levels", []):
        lvl_num = int(level.get("level", 5))
        keep_techs = lvl_num >= 3
        lvl_notes = level.get("notes", [])
        for ln in lvl_notes:
            t_ln = round(note_time(ln), 4)
            if t_ln in cluster_replacements:
                continue
            moved_sf = exact_move_map.get((t_ln, note_string(ln), note_fret(ln)))
            if moved_sf is not None:
                ln.update(
                    string=moved_sf[0], s=moved_sf[0], fret=moved_sf[1], f=moved_sf[1]
                )
        if cluster_replacements:
            retained = [
                ln
                for ln in lvl_notes
                if round(note_time(ln), 4) not in cluster_replacements
            ]
            existing_times = {round(note_time(ln), 4) for ln in lvl_notes}
            for t_rep, rep_list in sorted(cluster_replacements.items()):
                if t_rep not in existing_times:
                    continue
                chosen = (
                    rep_list[:1]
                    if lvl_num == 1
                    else rep_list[:2]
                    if lvl_num == 2
                    else rep_list
                )
                for src in chosen:
                    dd_item: dict[str, Any] = {
                        "string": src["string"],
                        "fret": src["fret"],
                        "time": src["time"],
                        "sus": src["sus"],
                        "expectedMidi": src["expectedMidi"],
                        "noteName": src["noteName"],
                        "t": src["t"],
                        "s": src["s"],
                        "f": src["f"],
                        "d": src["sus"],
                        "midi": src["expectedMidi"],
                    }
                    if src.get("layer") is not None:
                        dd_item["layer"] = src["layer"]
                    if keep_techs and src.get("pm"):
                        dd_item["techniques"] = ["palm_mute"]
                        dd_item["pm"] = True
                    retained.append(dd_item)
            lvl_notes = retained
        _clamp_same_string_overlaps(lvl_notes)
        for idx_ln, ln in enumerate(lvl_notes):
            ln["id"] = f"dd-L{lvl_num}-{idx_ln}"
        validate_string_intervals(lvl_notes)
        level["notes"] = lvl_notes
        level["note_count"] = len(lvl_notes)

    from src.ml.lead_tab_refiner import generate_fret_hand_anchors

    result.update(
        notes=notes,
        chords=[],
        templates=[],
        anchors=generate_fret_hand_anchors(notes),
    )
    result = with_feedback_chords(result)
    return result, dict(
        before=audit_sounding_grips(arrangement),
        after=audit_sounding_grips(result),
        edits=exact_edits,
        idiomatic_revoiced=idiomatic_revoiced,
        simplified_clusters=simplified_clusters,
        pending_cluster_reviews=pending_cluster_reviews,
        compact_decisions=compact_decisions,
    )


def preserve_existing_arrangement_beats(
    updated_arrangement: dict[str, Any],
    existing_arrangement: dict[str, Any],
) -> dict[str, Any]:
    """Preserve user-edited FeedBack ``beats`` arrays when updating an installed arrangement."""
    out = deepcopy(updated_arrangement)
    if (
        isinstance(existing_arrangement.get("beats"), list)
        and existing_arrangement["beats"]
    ):
        out["beats"] = deepcopy(existing_arrangement["beats"])
    return out


def natural_guitar_notes(
    notes: list[dict[str, Any]],
    open_midi: tuple[int, ...],
    *,
    capo: int = 0,
    allow_cluster_simplification: bool = True,
    prefer_common: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply natural chord revoicing and optional cluster simplification to raw notes."""
    if not notes:
        return [], {
            "edits": [],
            "idiomatic_revoiced": 0,
            "simplified_clusters": [],
            "pending_cluster_reviews": [],
        }
    tuning = [
        int(op) - int(base) - int(capo)
        for op, base in zip(open_midi, STANDARD_OPEN_MIDI, strict=True)
    ]
    wire_notes = []
    for idx, n in enumerate(notes):
        t_val = note_time(n)
        d_val = _duration(n) or 0.12
        s_val = note_string(n)
        f_val = note_fret(n)
        midi_val = int(open_midi[s_val]) + f_val
        wire_notes.append(
            {
                **n,
                "_src_note_idx": idx,
                "time": t_val,
                "t": t_val,
                "sus": d_val,
                "d": d_val,
                "string": s_val,
                "s": s_val,
                "fret": f_val,
                "f": f_val,
                "expectedMidi": midi_val,
                "midi": midi_val,
            }
        )
    arr_out, report = revoice_natural_guitar_chords(
        {"notes": wire_notes, "tuning": tuning, "capo": int(capo)},
        allow_cluster_simplification=allow_cluster_simplification,
        prefer_common=prefer_common,
    )
    out_notes: list[dict[str, Any]] = []
    for wn in flatten_chord_notes(arr_out):
        src_idx = wn.pop("_src_note_idx", None)
        s_val = note_string(wn)
        f_val = note_fret(wn)
        t_val = note_time(wn)
        d_val = _duration(wn)
        midi_val = int(open_midi[s_val]) + f_val
        if src_idx is not None:
            orig = dict(notes[src_idx])
            orig["string"] = s_val
            orig["fret"] = f_val
            orig["midi"] = midi_val
            if "s" in orig:
                orig["s"] = s_val
            if "f" in orig:
                orig["f"] = f_val
            for dk in ("d", "dur", "sus", "duration"):
                if dk in orig:
                    orig[dk] = d_val
            out_notes.append(orig)
        else:
            created: dict[str, Any] = {
                "t": t_val,
                "d": d_val,
                "string": s_val,
                "fret": f_val,
                "midi": midi_val,
            }
            if wn.get("layer") is not None:
                created["layer"] = wn["layer"]
            if wn.get("techniques"):
                created["techniques"] = list(wn["techniques"])
            out_notes.append(created)
    out_notes.sort(
        key=lambda item: (note_time(item), note_string(item), note_fret(item))
    )
    return out_notes, report
