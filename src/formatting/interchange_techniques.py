"""Match explicit slide destinations in ordered, expanded source events."""

from __future__ import annotations

from typing import Any

from src.models.note_events import note_dur, note_fret, note_string, note_time
from src.models.technique_flags import expanded_techniques


def slide_destinations(notes: list[dict[str, Any]]) -> dict[int, int]:
    """Link only contiguous attacks that reach the named fret on the same string."""
    links = {}
    previous: dict[int, int] = {}
    for index, note in enumerate(notes):
        string = note_string(note)
        prior = previous.get(string)
        previous[string] = index
        if prior is None:
            continue
        source = notes[prior]
        target = source.get("slide_to_fret", source.get("sl"))
        gap = note_time(note) - note_time(source) - note_dur(source)
        if (
            target == note_fret(note)
            and 0 <= target <= 24
            and 0 <= note_fret(source) <= 24
            and target != note_fret(source)
            and "slide" in expanded_techniques(source)
            and note_time(note) > note_time(source)
            and -0.0001 <= gap <= 0.0011
        ):
            links[prior] = index
    return links
