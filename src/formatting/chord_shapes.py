"""Pitch-preserving chord recognition and FeedBack chord-event serialization."""

from __future__ import annotations

from typing import Any

from src.models.chord_events import flatten_chord_notes

NAMES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
QUALITIES = (
    ("", (0, 4, 7)),
    ("m", (0, 3, 7)),
    ("7", (0, 4, 7, 10)),
    ("maj7", (0, 4, 7, 11)),
    ("m7", (0, 3, 7, 10)),
    ("m7b5", (0, 3, 6, 10)),
    ("dim", (0, 3, 6)),
    ("dim7", (0, 3, 6, 9)),
    ("aug", (0, 4, 8)),
    ("sus2", (0, 2, 7)),
    ("sus4", (0, 5, 7)),
    ("7sus4", (0, 5, 7, 10)),
    ("7sus2", (0, 2, 7, 10)),
    ("6", (0, 4, 7, 9)),
    ("m6", (0, 3, 7, 9)),
    ("6/9", (0, 2, 4, 7, 9)),
    ("m6/9", (0, 2, 3, 7, 9)),
    ("add9", (0, 2, 4, 7)),
    ("madd9", (0, 2, 3, 7)),
    ("add11", (0, 4, 5, 7)),
    ("madd11", (0, 3, 5, 7)),
    ("9", (0, 2, 4, 7, 10)),
    ("maj9", (0, 2, 4, 7, 11)),
    ("m9", (0, 2, 3, 7, 10)),
    ("11", (0, 2, 5, 7, 10)),
    ("m11", (0, 3, 5, 7, 10)),
    ("13", (0, 4, 7, 9, 10)),
    ("5", (0, 7)),
    ("7 (no3)", (0, 7, 10)),
    ("maj7 (no3)", (0, 7, 11)),
)
OPEN_FINGERINGS = {
    (-1, 3, 2, 0, 1, 0): (-1, 3, 2, -1, 1, -1),
    (-1, 3, 2, 0, 0, 0): (-1, 3, 2, -1, -1, -1),
    (-1, 3, 2, 0, 3, 0): (-1, 2, 1, -1, 3, -1),
    (-1, 3, 2, 0, 3, -1): (-1, 2, 1, -1, 3, -1),
    (-1, 3, 2, 0, 3, 3): (-1, 2, 1, -1, 3, 4),
    (-1, 3, 2, 3, 1, 0): (-1, 3, 2, 4, 1, -1),
    (-1, 0, 2, 2, 1, 0): (-1, -1, 2, 3, 1, -1),
    (-1, 0, 2, 0, 1, 0): (-1, -1, 2, -1, 1, -1),
    (-1, 0, 2, 2, 2, 0): (-1, -1, 1, 2, 3, -1),
    (-1, 0, 2, 0, 2, 0): (-1, -1, 2, -1, 3, -1),
    (-1, 0, 2, 1, 2, 0): (-1, -1, 2, 1, 3, -1),
    (-1, 0, 2, 2, 0, 0): (-1, -1, 2, 3, -1, -1),
    (-1, 0, 2, 2, 3, 0): (-1, -1, 1, 2, 3, -1),
    (0, 2, 2, 1, 0, 0): (-1, 2, 3, 1, -1, -1),
    (0, 2, 2, 0, 0, 0): (-1, 2, 3, -1, -1, -1),
    (0, 2, 0, 1, 0, 0): (-1, 2, -1, 1, -1, -1),
    (0, 2, 0, 0, 0, 0): (-1, 2, -1, -1, -1, -1),
    (0, 2, 2, 0, 3, 0): (-1, 1, 2, -1, 4, -1),
    (0, 2, 2, 0, 3, 3): (-1, 1, 2, -1, 3, 4),
    (0, 2, 2, 2, 0, 0): (-1, 2, 3, 4, -1, -1),
    (-1, -1, 0, 2, 3, 2): (-1, -1, -1, 1, 3, 2),
    (-1, -1, 0, 2, 3, 1): (-1, -1, -1, 2, 3, 1),
    (-1, -1, 0, 2, 1, 2): (-1, -1, -1, 2, 1, 3),
    (-1, -1, 0, 2, 2, 2): (-1, -1, -1, 1, 1, 1),
    (-1, -1, 0, 2, 1, 1): (-1, -1, -1, 2, 1, 1),
    (-1, -1, 0, 2, 3, 0): (-1, -1, -1, 1, 3, -1),
    (-1, -1, 0, 2, 3, 3): (-1, -1, -1, 1, 2, 3),
    (3, 2, 0, 0, 0, 3): (2, 1, -1, -1, -1, 3),
    (3, 2, 0, 0, 3, 3): (2, 1, -1, -1, 3, 4),
    (3, 2, 0, 0, 0, 1): (3, 2, -1, -1, -1, 1),
    (-1, 2, 0, 0, 3, 3): (-1, 1, -1, -1, 3, 4),
    (-1, 2, 0, 0, 0, 3): (-1, 1, -1, -1, -1, 3),
    (-1, 2, 1, 2, 0, 2): (-1, 2, 1, 3, -1, 4),
    (-1, -1, 3, 2, 1, 0): (-1, -1, 3, 2, 1, -1),
    (1, -1, 3, 2, 1, 0): (1, -1, 4, 3, 2, -1),
}
MOVABLE_FINGERINGS = (
    ((0, 2, 2, 1, 0, 0), (1, 3, 4, 2, 1, 1)),
    ((0, 2, 2, 0, 0, 0), (1, 3, 4, 1, 1, 1)),
    ((0, 2, 0, 1, 0, 0), (1, 3, 1, 2, 1, 1)),
    ((0, 2, 0, 0, 0, 0), (1, 3, 1, 1, 1, 1)),
    ((0, 2, 2, 2, 0, 0), (1, 2, 3, 4, 1, 1)),
    ((-1, 0, 2, 2, 1, 0), (-1, 1, 3, 4, 2, 1)),
    ((-1, 0, 2, 2, 2, 0), (-1, 1, 3, 3, 3, 1)),
    ((-1, 0, 2, 2, 1, -1), (-1, 1, 3, 4, 2, -1)),
    ((-1, 0, 2, 2, 2, -1), (-1, 1, 3, 3, 3, -1)),
    ((-1, 0, 2, 0, 1, 0), (-1, 1, 3, 1, 2, 1)),
    ((-1, 0, 2, 0, 2, 0), (-1, 1, 3, 1, 4, 1)),
    ((-1, 0, 2, 1, 2, 0), (-1, 1, 3, 2, 4, 1)),
    ((-1, 0, 2, 2, 0, 0), (-1, 1, 3, 4, 1, 1)),
    ((-1, 0, 2, 2, 3, 0), (-1, 1, 2, 3, 4, 1)),
    ((-1, 0, 2, 0, 1, -1), (-1, 1, 3, 1, 2, -1)),
    ((-1, 0, 2, 0, 2, -1), (-1, 1, 3, 1, 4, -1)),
    ((-1, 0, 2, 1, 2, -1), (-1, 1, 3, 2, 4, -1)),
    ((0, -1, 0, 0, 0, -1), (1, -1, 2, 3, 4, -1)),
    ((0, -1, 0, 1, 0, -1), (1, -1, 2, 3, 1, -1)),
    ((0, -1, 1, 1, 0, -1), (1, -1, 3, 4, 2, -1)),
    ((1, -1, 0, 2, 1, -1), (2, -1, 1, 4, 3, -1)),
    ((-1, 1, 0, 1, 1, -1), (-1, 2, 1, 3, 3, -1)),
    ((-1, 2, 0, 2, 3, -1), (-1, 2, 1, 3, 4, -1)),
    ((-1, 1, 0, 2, 1, -1), (-1, 2, 1, 4, 3, -1)),
    ((-1, 1, 1, 0, 1, -1), (-1, 2, 3, 1, 4, -1)),
    ((-1, -1, 1, 0, 1, -1), (-1, -1, 2, 1, 3, -1)),
    ((-1, -1, 0, 1, 0, 1), (-1, -1, 1, 3, 2, 4)),
)


def chord_name(pitches: list[int]) -> str:
    """Match all pitch classes, retaining inversion and missing-fifth information."""
    bass = min(pitches) % 12
    pcs = {p % 12 for p in pitches}
    if len(pcs) == 1:
        return f"{NAMES[bass]} octaves"
    matches = []
    for root in sorted(pcs):
        intervals = {(p - root) % 12 for p in pcs}
        for rank, (quality, required) in enumerate(QUALITIES):
            full = intervals == set(required)
            omitted = (
                7 in required
                and (3 in required or 4 in required)
                and intervals == set(required) - {7}
            )
            if full or omitted:
                suffix = " (no5)" if omitted else ""
                inversion = f"/{NAMES[bass]}" if bass != root else ""
                matches.append(
                    (
                        (not full, root != bass, rank),
                        f"{NAMES[root]}{quality}{suffix}{inversion}",
                    )
                )
    if matches:
        return min(matches)[1]
    if len(pcs) == 2:
        span = (max(pitches) - min(pitches)) % 12
        if span == 2:
            return f"{NAMES[bass]}sus2 (no5)"
        if span == 10:
            return f"{NAMES[bass]}7 (shell)"
        if span == 11 and max(pitches) - min(pitches) >= 11:
            return f"{NAMES[bass]}maj7 (shell)"
    return "+".join(NAMES[p] for p in sorted(pcs))


def chord_fingers(frets: list[int]) -> list[int]:
    """Supply familiar open/barre fingerings without changing any sounding note."""
    key = tuple(frets)
    if key in OPEN_FINGERINGS:
        return list(OPEN_FINGERINGS[key])
    for base in range(1, 20):
        for shape, fingers in MOVABLE_FINGERINGS:
            if key == tuple(f + base if f >= 0 else -1 for f in shape):
                return list(fingers)
    positive = sorted({f for f in frets if f > 0})
    if not positive or positive[-1] - positive[0] > 3:
        return [-1] * 6
    for fret in positive:
        strings = [s for s, f in enumerate(frets) if f == fret]
        if any(0 <= f < fret for f in frets[strings[0] : strings[-1] + 1]):
            return [-1] * 6
    return [positive.index(f) + 1 if f > 0 else -1 for f in frets]


def _time(note: dict[str, Any]) -> float:
    return float(note.get("time", note.get("t", 0.0)))


def _duration(note: dict[str, Any]) -> float:
    return float(note.get("sus", note.get("d", note.get("duration", 0.0))))


def recognize_chord_shapes(
    notes: list[dict[str, Any]], open_midi: list[int] | tuple[int, ...]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Recognize simultaneous/short-strummed grips, never merging same-string runs."""
    ordered = sorted(enumerate(notes), key=lambda item: _time(item[1]))
    templates: list[dict[str, Any]] = []
    shapes: list[dict[str, Any]] = []
    lookup: dict[Any, int] = {}
    index = 0
    while index < len(ordered):
        group = [ordered[index]]
        start = _time(group[0][1])
        strings = {int(group[0][1].get("string", group[0][1].get("s", 0)))}
        index += 1
        while index < len(ordered):
            _, note = ordered[index]
            string = int(note.get("string", note.get("s", 0)))
            if (
                _time(note) - start > 0.080
                or string in strings
                or note.get("layer") != group[0][1].get("layer")
                or min(_time(n) + _duration(n) for _, n in group) <= _time(note)
            ):
                break
            group.append(ordered[index])
            strings.add(string)
            index += 1
        if len(group) < 2 or group[0][1].get("layer") == "vocal_to_guitar":
            continue
        frets = [-1] * 6
        for _, note in group:
            string = int(note.get("string", note.get("s", 0)))
            if not 0 <= string < 6:
                raise ValueError("Chord string outside guitar range")
            frets[string] = int(note.get("fret", note.get("f", 0)))
        key = tuple(frets)
        if key not in lookup:
            cid = len(templates)
            lookup[key] = cid
            pitches = [open_midi[s] + f for s, f in enumerate(frets) if f >= 0]
            templates.append(
                dict(
                    chord_id=cid,
                    name=chord_name(pitches),
                    frets=frets,
                    fingers=chord_fingers(frets),
                )
            )
        template = templates[lookup[key]]
        end = min(_time(n) + _duration(n) for _, n in group)
        shapes.append(
            dict(
                time=start,
                duration=end - start,
                chord_id=template["chord_id"],
                name=template["name"],
                frets=frets,
                note_indices=[i for i, _ in group],
            )
        )
    return templates, shapes


def with_feedback_chords(arrangement: dict[str, Any]) -> dict[str, Any]:
    """Emit the installed player's chord schema without duplicated or retimed notes."""
    notes = flatten_chord_notes(arrangement)
    tuning = arrangement.get("tuning", [0] * 6)
    capo = arrangement.get("capo", 0)
    opened = [
        base + shift + capo for base, shift in zip((40, 45, 50, 55, 59, 64), tuning)
    ]
    templates, shapes = recognize_chord_shapes(notes, opened)
    grouped = set()
    chords, handshapes = [], []
    for shape in shapes:
        indices = shape["note_indices"]
        selected = [notes[i] for i in indices]
        simultaneous = all(_time(n) == shape["time"] for n in selected)
        if simultaneous:
            children = []
            for note in selected:
                child = dict(note)
                child.pop("t", None)
                child.pop("time", None)
                children.append(child)
            chords.append(
                dict(t=shape["time"], id=shape["chord_id"], hd=False, notes=children)
            )
            grouped.update(indices)
        handshapes.append(
            dict(
                chord_id=shape["chord_id"],
                start_time=shape["time"],
                end_time=shape["time"] + shape["duration"],
                arp=not simultaneous,
            )
        )
    result = dict(arrangement)
    result.update(
        notes=[n for i, n in enumerate(notes) if i not in grouped],
        chords=chords,
        templates=[dict(t, displayName=t["name"]) for t in templates],
        handshapes=handshapes,
        chord_templates=templates,
        shapes=[{k: v for k, v in s.items() if k != "note_indices"} for s in shapes],
    )
    return result
