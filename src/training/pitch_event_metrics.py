"""Diagnostic comparison of tablature, MIDI-pitch and onset event identity."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Mapping, Sequence

from src.models.chart import CanonicalNote
from src.training.event_metrics import _score_groups


def compare_event_identity(
    predictions: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    *,
    open_midi: Sequence[int],
    end_time: float,
) -> dict[str, Any]:
    """Relax identity while retaining every event and one-to-one onset matching.

    Tuning is explicit. Simultaneous unisons and duplicate predictions remain
    separate events, so a single reference cannot absorb multiple predictions.
    Pair counts describe nearby same-pitch predictions on different strings;
    they are not necessarily erroneous or safe to remove.
    """
    if (
        len(open_midi) != 6
        or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value <= 127
            for value in open_midi
        )
        or isinstance(end_time, bool)
        or not math.isfinite(end_time)
        or end_time <= 0
    ):
        raise ValueError("Explicit six-string tuning and positive end time required")
    populations = []
    excluded = []
    for values in (predictions, references):
        notes = [CanonicalNote.model_validate(dict(value)) for value in values]
        populations.append([note for note in notes if note.t < end_time])
        excluded.append(sum(note.t >= end_time for note in notes))
    result = {
        "metric_version": "event-identity-relaxation-v1",
        "open_midi": list(open_midi),
        "predicted_events": len(populations[0]),
        "reference_events": len(populations[1]),
        "excluded_predictions": excluded[0],
        "excluded_references": excluded[1],
        "scores": {},
    }
    for identity in ("string_fret", "midi_pitch", "onset_only"):
        groups = []
        for notes in populations:
            grouped = defaultdict(list)
            for note in notes:
                key = (
                    (note.string, note.fret)
                    if identity == "string_fret"
                    else (open_midi[note.string] + note.fret, 0)
                    if identity == "midi_pitch"
                    else (0, 0)
                )
                grouped[key].append(note.t)
            groups.append({key: sorted(times) for key, times in grouped.items()})
        result["scores"][identity] = {
            str(ms): _score_groups(*groups, ms / 1000) for ms in (25, 50, 100)
        }
    for ms in ("25", "50", "100"):
        counts = [
            result["scores"][key][ms]["true_positives"]
            for key in ("string_fret", "midi_pitch", "onset_only")
        ]
        if counts != sorted(counts):
            raise ValueError("Relaxed matching cannot reduce optimal match counts")
    result["cross_string_same_pitch_pairs_within_50ms"] = {}
    for label, notes in zip(("predictions", "references"), populations):
        ordered = sorted(notes, key=lambda note: note.t)
        pairs = 0
        for index, note in enumerate(ordered):
            for other in ordered[index + 1 :]:
                if other.t - note.t > 0.05 + 1e-12:
                    break
                pairs += int(
                    note.string != other.string
                    and open_midi[note.string] + note.fret
                    == open_midi[other.string] + other.fret
                )
        result["cross_string_same_pitch_pairs_within_50ms"][label] = pairs
    return result
