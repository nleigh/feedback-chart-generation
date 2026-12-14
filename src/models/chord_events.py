"""Lossless expansion of FeedBack chord events for chart consumers."""

from __future__ import annotations

from typing import Any


def flatten_chord_notes(arrangement: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand explicit chord children once, retaining their parent's onset."""
    notes = [dict(n) for n in arrangement.get("notes", [])]
    templates = arrangement.get("templates", [])
    for chord in arrangement.get("chords", []):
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
        frets = templates[cid].get("frets", [])
        if len(frets) != 6:
            raise ValueError("Chord template requires six frets")
        seen = set()
        for child in children:
            string = child.get("string", child.get("s"))
            fret = child.get("fret", child.get("f"))
            if (
                not isinstance(string, int)
                or not 0 <= string < 6
                or string in seen
                or frets[string] != fret
            ):
                raise ValueError("Chord notes disagree with template strings/frets")
            seen.add(string)
            notes.append(dict(child, t=chord["t"], time=chord["t"]))
    return sorted(
        notes,
        key=lambda n: (n.get("time", n.get("t", 0)), n.get("string", n.get("s", 0))),
    )
