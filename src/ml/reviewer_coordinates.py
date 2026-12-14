"""Deterministic event membership and coordinate checks for visual chart review."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from src.formatting.chart_serializer import midi_to_note_name
from src.models.chart import CanonicalNote


@dataclass(frozen=True)
class ReviewEvent:
    """One event on the original chart timeline with a packet-local identity."""

    event_id: str
    t: float
    d: float
    string: int
    fret: int
    midi: int
    pitch_name: str
    carry_in: bool


def review_events(
    notes: list[dict[str, Any]], open_midi: tuple[int, ...], start: float, end: float
) -> list[ReviewEvent]:
    """Select attacks and carried sustains, deriving pitch from effective tuning."""
    if len(open_midi) != 6 or any(
        not isinstance(pitch, int) or isinstance(pitch, bool) or not 0 <= pitch <= 127
        for pitch in open_midi
    ):
        raise ValueError("Expected six effective open MIDI pitches")
    if not math.isfinite(end) or not 0 <= start < end:
        raise ValueError("Invalid chart review interval")
    result = []
    for index, raw in enumerate(notes):
        note = CanonicalNote.model_validate(raw)
        if note.t >= end or (note.t < start and note.t + note.d <= start):
            continue
        midi = open_midi[note.string] + note.fret
        declared = (raw.get("midi"), note.expectedMidi)
        if midi > 127 or any(value is not None and midi != value for value in declared):
            raise ValueError("Source candidate has inconsistent sounding pitch")
        result.append(
            ReviewEvent(
                f"N{index + 1:02d}",
                note.t,
                note.d,
                note.string,
                note.fret,
                midi,
                midi_to_note_name(midi),
                note.t < start,
            )
        )
    return sorted(result, key=lambda event: (event.t, event.string, event.fret))


def verify_reviewer_coordinates(answer: object, events: list[ReviewEvent]) -> bool:
    """Require exact readback of all event IDs, strings and frets before review."""
    if not events or not isinstance(answer, dict) or set(answer) != {"notes"}:
        return False
    notes = answer["notes"]
    if not isinstance(notes, list) or len(notes) != len(events):
        return False
    expected = {event.event_id: (event.string, event.fret) for event in events}
    if len(expected) != len(events):
        return False
    for note in notes:
        if (
            not isinstance(note, dict)
            or set(note) != {"id", "string", "fret"}
            or not isinstance(note["id"], str)
            or any(
                not isinstance(note[field], int) or isinstance(note[field], bool)
                for field in ("string", "fret")
            )
            or expected.pop(note["id"], None) != (note["string"], note["fret"])
        ):
            return False
    return not expected
