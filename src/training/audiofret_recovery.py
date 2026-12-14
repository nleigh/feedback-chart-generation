"""Experimental TAB recovery without modifying baseline decoder history."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from src.training.audiofret_strict_context import detector_groups

Tab = tuple[int, int]


@dataclass(frozen=True)
class _Position:
    start: float
    end: float
    group: int
    string: int
    fret: int


def whole_song_tab_ranges(
    notes: list[dict[str, Any]], *, note_limit: int = 80
) -> list[tuple[int, int]]:
    """Cover every detector event once, with cuts between complete onset groups."""
    if note_limit < 1:
        raise ValueError("Chunk note limit must be positive")
    ranges = []
    first = 0
    for start, stop in detector_groups(notes):
        if stop - start > note_limit:
            raise ValueError("One onset group exceeds the chunk note limit")
        if stop - first > note_limit:
            ranges.append((first, start))
            first = start
    if notes:
        ranges.append((first, len(notes)))
    return ranges


def recover_unvoiced_tabs(
    notes: list[dict[str, Any]],
    baseline: list[Tab | None],
    proposals: list[Tab | None],
    opened: tuple[int, ...],
    *,
    max_span: int = 5,
) -> tuple[list[Tab | None], dict[int, str]]:
    """Fill only unvoiced slots with exact-pitch positions that avoid new conflicts."""
    if len(notes) != len(baseline) or len(notes) != len(proposals):
        raise ValueError("TAB assignments must correspond to every detector note")
    if len(opened) != 6 or max_span < 0:
        raise ValueError("Expected six strings and a nonnegative fret span")
    groups = [
        group
        for group, (start, stop) in enumerate(detector_groups(notes))
        for _ in range(start, stop)
    ]

    def position(index: int, tab: Tab) -> _Position:
        string, fret = tab
        note = notes[index]
        start, duration = float(note["start"]), float(note["duration"])
        if (
            not 0 <= string < 6
            or not 0 <= fret <= 24
            or opened[string] + fret != int(note["pitch"])
            or not math.isfinite(start + duration)
            or duration <= 0
        ):
            raise ValueError(
                f"Invalid exact-pitch TAB interval at detector slot {index}"
            )
        return _Position(start, start + duration, groups[index], string, fret)

    result = list(baseline)
    occupied = [
        position(index, tab) for index, tab in enumerate(baseline) if tab is not None
    ]
    rejected = {}
    for index, tab in enumerate(proposals):
        if baseline[index] is not None or tab is None:
            continue
        proposed = position(index, tab)
        concurrent = [
            old
            for old in occupied
            if proposed.group == old.group
            or (proposed.start < old.end and old.start < proposed.end)
        ]
        if any(old.string == proposed.string for old in concurrent):
            rejected[index] = "string_conflict"
        elif proposed.fret > 0 and any(
            old.fret > 0 and abs(old.fret - proposed.fret) > max_span
            for old in concurrent
        ):
            rejected[index] = "fret_span_conflict"
        else:
            result[index] = tab
            occupied.append(proposed)
    return result, rejected
