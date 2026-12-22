"""Lossless expansion of FeedBack chord events for chart consumers."""

from __future__ import annotations

from typing import Any


def flatten_chord_notes(arrangement: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand explicit chord children once, retaining their parent's onset."""
    singles = arrangement.get("notes", [])
    chords = arrangement.get("chords", [])
    templates = arrangement.get("templates", [])
    if not isinstance(singles, list) or not all(isinstance(n, dict) for n in singles):
        raise ValueError("Arrangement notes must be a list of objects")
    if not isinstance(chords, list) or not isinstance(templates, list):
        raise ValueError("Chords and templates must be lists")
    notes = [dict(n) for n in singles]
    for chord in chords:
        if not isinstance(chord, dict) or "t" not in chord:
            raise ValueError("Chord requires an onset")
        cid = chord.get("id")
        if (
            isinstance(cid, bool)
            or not isinstance(cid, int)
            or not 0 <= cid < len(templates)
        ):
            raise ValueError("Chord references an absent template")
        children = chord.get("notes")
        if not isinstance(children, list) or len(children) < 2:
            raise ValueError("Chord requires at least two explicit notes")
        template = templates[cid]
        frets = template.get("frets") if isinstance(template, dict) else None
        if not isinstance(frets, list) or len(frets) != 6:
            raise ValueError("Chord template requires six frets")
        seen = set()
        for child in children:
            if not isinstance(child, dict):
                raise ValueError("Chord notes must be objects")
            string = child.get("string", child.get("s"))
            fret = child.get("fret", child.get("f"))
            if (
                not isinstance(string, int)
                or isinstance(string, bool)
                or not 0 <= string < 6
                or string in seen
                or isinstance(fret, bool)
                or frets[string] != fret
            ):
                raise ValueError("Chord notes disagree with template strings/frets")
            seen.add(string)
            notes.append(dict(child, t=chord["t"], time=chord["t"]))
    return sorted(
        notes,
        key=lambda n: (n.get("time", n.get("t", 0)), n.get("string", n.get("s", 0))),
    )
