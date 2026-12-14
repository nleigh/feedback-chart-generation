from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from src.models.chart import CanonicalNote, normalize_note_coordinates


def _interval(note: Mapping[str, Any]) -> tuple[float, float, int, int]:
    canonical = CanonicalNote.model_validate(dict(note))
    return canonical.t, canonical.d, canonical.string, canonical.fret


def validate_string_intervals(notes: Sequence[Mapping[str, Any]]) -> None:
    """Reject simultaneous events or overlapping sustains on one string."""
    grouped: dict[int, list[tuple[float, float]]] = {}
    for note in notes:
        time, sustain, string, _ = _interval(note)
        grouped.setdefault(string, []).append((time, sustain))
    for string, intervals in grouped.items():
        previous: tuple[float, float] | None = None
        for time, sustain in sorted(intervals):
            if previous is not None:
                start, duration = previous
                if (
                    math.isclose(time, start, rel_tol=0, abs_tol=1e-8)
                    or time < start + duration - 1e-4
                ):
                    raise ValueError(
                        f"Conflicting notes on string {string} at {time:.4f}s"
                    )
            previous = time, sustain


def resolve_string_conflicts(
    notes: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Select the strongest simultaneous candidate and end sustains at new onsets.

    Equal-confidence candidates use the lower fret as a deterministic tie break.
    This enforces a structural constraint and does not certify musical accuracy.
    Input mappings are preserved; changes are made only to copied note events.
    """
    grouped: dict[int, list[dict[str, Any]]] = {}
    for note in notes:
        time, sustain, string, fret = _interval(note)
        confidence = float(note.get("confidence", 0.0))
        if not math.isfinite(confidence):
            raise ValueError("Note confidence must be finite")
        normalized = normalize_note_coordinates(note)
        grouped.setdefault(string, []).append(normalized)
    result: list[dict[str, Any]] = []
    for group in grouped.values():
        selected: list[dict[str, Any]] = []
        for note in sorted(
            group,
            key=lambda n: (n["time"], -float(n.get("confidence", 0.0)), n["fret"]),
        ):
            if selected:
                previous = selected[-1]
                if math.isclose(
                    note["time"], previous["time"], rel_tol=0, abs_tol=1e-8
                ):
                    continue
                if previous["time"] + previous["sus"] > note["time"]:
                    previous["sus"] = round(note["time"] - previous["time"], 4)
            selected.append(note)
        result.extend(selected)
    result.sort(key=lambda n: (n["time"], n["string"], n["fret"]))
    validate_string_intervals(result)
    return result
