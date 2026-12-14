"""Continuous string/fret interval coverage, independent of onset matching."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Mapping, Sequence

from src.models.chart import CanonicalNote

INTERVAL_METRIC_VERSION = "string-fret-continuous-coverage-v1"


def _union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        elif end > start:
            merged.append((start, end))
    return merged


def _intersection(
    first: list[tuple[float, float]], second: list[tuple[float, float]]
) -> float:
    total = 0.0
    i = j = 0
    while i < len(first) and j < len(second):
        start = max(first[i][0], second[j][0])
        end = min(first[i][1], second[j][1])
        total += max(0.0, end - start)
        if first[i][1] <= second[j][1]:
            i += 1
        else:
            j += 1
    return total


def evaluate_interval_coverage(
    predictions: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    *,
    end_time: float,
) -> dict[str, Any]:
    """Measure exact interval overlap per string/fret, clipped to the recording.

    Union totals count simultaneous strings separately but never double-count
    overlapping predictions on the same string/fret. Duration buckets instead
    count each reference event's clipped duration, so overlapping reference
    events can contribute twice. Bucket assignment uses original duration.
    Zero-duration events contribute a bucket count but no interval seconds.
    This measures occupancy coverage, not onset or offset correctness.
    """
    if isinstance(end_time, bool) or not math.isfinite(end_time) or end_time <= 0:
        raise ValueError("Recording end must be finite and positive")
    grouped = []
    reference_notes = []
    excluded = []
    for values in (predictions, references):
        groups: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
        notes = []
        outside = 0
        for raw in values:
            note = CanonicalNote.model_validate(dict(raw))
            if note.t >= end_time:
                outside += 1
                continue
            notes.append(note)
            groups[(note.string, note.fret)].append(
                (note.t, min(end_time, note.t + note.d))
            )
        grouped.append({key: _union(intervals) for key, intervals in groups.items()})
        reference_notes = notes
        excluded.append(outside)
    predicted, reference = grouped
    predicted_seconds, reference_seconds = [
        sum(end - start for intervals in groups.values() for start, end in intervals)
        for groups in grouped
    ]
    overlap = sum(
        _intersection(intervals, reference.get(key, []))
        for key, intervals in predicted.items()
    )
    buckets = {
        name: {
            "reference_events": 0,
            "reference_event_seconds": 0.0,
            "covered_reference_event_seconds": 0.0,
        }
        for name in ("under_50ms", "50_to_250ms", "250ms_to_1s", "at_least_1s")
    }
    for note in reference_notes:
        bucket_name = (
            "under_50ms"
            if note.d < 0.05
            else "50_to_250ms"
            if note.d < 0.25
            else "250ms_to_1s"
            if note.d < 1
            else "at_least_1s"
        )
        bucket = buckets[bucket_name]
        end = min(end_time, note.t + note.d)
        bucket["reference_events"] += 1
        bucket["reference_event_seconds"] += end - note.t
        bucket["covered_reference_event_seconds"] += _intersection(
            [(note.t, end)], predicted.get((note.string, note.fret), [])
        )
    return {
        "metric_version": INTERVAL_METRIC_VERSION,
        "predicted_string_fret_seconds": predicted_seconds,
        "reference_string_fret_seconds": reference_seconds,
        "correct_string_fret_seconds": overlap,
        "false_string_fret_seconds": max(0.0, predicted_seconds - overlap),
        "missed_string_fret_seconds": max(0.0, reference_seconds - overlap),
        "excluded_prediction_events": excluded[0],
        "excluded_reference_events": excluded[1],
        "reference_duration_buckets": buckets,
    }
