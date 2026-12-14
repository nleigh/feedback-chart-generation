"""Onset scoring on note lists, preserving repeated and simultaneous events."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Mapping, Sequence

from src.models.chart import CanonicalNote
from src.training.metrics import _match_sorted_onsets

EVENT_METRIC_VERSION = "note-events-max-cardinality-min-distance-v1"


def score_note_event_onsets(
    predictions: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    *,
    tolerance_seconds: float,
    match_string_fret: bool = True,
) -> dict[str, Any]:
    """Score canonical events at an explicit tolerance, optionally ignoring pitch.

    Onset-only matching still validates every note coordinate. Empty populations
    score zero; duplicates remain separate events. Tolerance is in seconds.
    """
    if (
        isinstance(tolerance_seconds, bool)
        or not math.isfinite(tolerance_seconds)
        or tolerance_seconds < 0
    ):
        raise ValueError("Event tolerance must be finite and nonnegative")
    if not isinstance(match_string_fret, bool):
        raise ValueError("match_string_fret must be a boolean")

    predicted, _ = _group_events(predictions, match_string_fret=match_string_fret)
    reference, _ = _group_events(references, match_string_fret=match_string_fret)
    return _score_groups(predicted, reference, tolerance_seconds)


def _group_events(
    values: Sequence[Mapping[str, Any]],
    end_time: float | None = None,
    *,
    match_string_fret: bool = True,
) -> tuple[dict[tuple[int, int], list[float]], int]:
    groups: dict[tuple[int, int], list[float]] = defaultdict(list)
    excluded = 0
    for value in values:
        note = CanonicalNote.model_validate(dict(value))
        if end_time is not None and note.t >= end_time:
            excluded += 1
            continue
        key = (note.string, note.fret) if match_string_fret else (0, 0)
        groups[key].append(note.t)
    return {key: sorted(times) for key, times in groups.items()}, excluded


def _score_groups(
    predictions: dict[tuple[int, int], list[float]],
    references: dict[tuple[int, int], list[float]],
    tolerance_seconds: float,
) -> dict[str, Any]:
    n_predicted = sum(map(len, predictions.values()))
    n_reference = sum(map(len, references.values()))
    matched = sum(
        len(
            _match_sorted_onsets(
                predictions.get(key, []),
                references.get(key, []),
                tolerance_seconds + 1e-12,
            )
        )
        for key in predictions.keys() | references.keys()
    )
    return {
        "true_positives": matched,
        "precision": matched / n_predicted if n_predicted else 0.0,
        "recall": matched / n_reference if n_reference else 0.0,
        "f1": 2 * matched / (n_predicted + n_reference)
        if n_predicted + n_reference
        else 0.0,
        "false_additions_count": n_predicted - matched,
        "missed_reference_count": n_reference - matched,
        "missed_reference_rate": (n_reference - matched) / n_reference
        if n_reference
        else 0.0,
    }


def evaluate_note_events(
    predictions: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    *,
    end_time: float | None = None,
) -> dict[str, Any]:
    """Match every event once per string/fret using exact millisecond tolerances.

    Optional end_time restricts onsets to [0, end_time). Duplicate notes remain
    separate events, and all chart frets 0..24 participate. Sustain is validated
    but is not part of onset matching. Empty populations have zero F1.
    """
    if end_time is not None and (not math.isfinite(end_time) or end_time <= 0):
        raise ValueError("Event window end must be finite and positive")

    predicted, excluded_predictions = _group_events(predictions, end_time)
    reference, excluded_references = _group_events(references, end_time)
    n_predicted = sum(map(len, predicted.values()))
    n_reference = sum(map(len, reference.values()))
    scores = {}
    for milliseconds in (25, 50, 100):
        scores[str(milliseconds)] = _score_groups(
            predicted, reference, milliseconds / 1000
        )
    return {
        "event_metric_version": EVENT_METRIC_VERSION,
        "predicted_events": n_predicted,
        "reference_events": n_reference,
        "excluded_outside_window_predictions": excluded_predictions,
        "excluded_outside_window_references": excluded_references,
        "scores_by_tolerance_ms": scores,
    }


def _percentile_linear(sorted_values: list[float], percentile: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (percentile / 100.0) * (len(sorted_values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return sorted_values[int(rank)]
    fraction = rank - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def onset_timing_error_p99_ms(
    predictions: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    *,
    end_time: float | None = None,
    match_string_fret: bool = True,
    tolerance_seconds: float = 0.05,
) -> dict[str, Any]:
    """Score the 99th-percentile absolute onset error across matched events.

    Events are grouped and matched with the same monotone tolerance matching
    used by :func:`score_note_event_onsets`, then the tail of the absolute
    onset error distribution is reported in milliseconds. The percentile is
    ``None`` when no events match.

    Args:
        predictions: Predicted canonical note mappings.
        references: Reference canonical note mappings.
        end_time: Optional exclusive onset window end in seconds.
        match_string_fret: Whether matching requires identical string/fret.
        tolerance_seconds: Matching tolerance in seconds (default 50 ms).

    Returns:
        A dict with ``event_metric_version``, ``matched_events``,
        ``tolerance_seconds``, and ``onset_timing_error_p99_ms``.

    Raises:
        ValueError: If tolerance, window, or matching parameters are invalid.
    """
    if (
        isinstance(tolerance_seconds, bool)
        or not math.isfinite(tolerance_seconds)
        or tolerance_seconds < 0
    ):
        raise ValueError("Event tolerance must be finite and nonnegative")
    if not isinstance(match_string_fret, bool):
        raise ValueError("match_string_fret must be a boolean")
    if end_time is not None and (not math.isfinite(end_time) or end_time <= 0):
        raise ValueError("Event window end must be finite and positive")

    predicted, _ = _group_events(
        predictions, end_time, match_string_fret=match_string_fret
    )
    reference, _ = _group_events(
        references, end_time, match_string_fret=match_string_fret
    )
    errors: list[float] = []
    for key in predicted.keys() | reference.keys():
        pairs = _match_sorted_onsets(
            predicted.get(key, []),
            reference.get(key, []),
            tolerance_seconds + 1e-12,
        )
        errors.extend(abs(pred - ref) * 1000.0 for pred, ref in pairs)
    errors.sort()
    return {
        "event_metric_version": EVENT_METRIC_VERSION,
        "matched_events": len(errors),
        "tolerance_seconds": tolerance_seconds,
        "onset_timing_error_p99_ms": _percentile_linear(errors, 99.0),
    }
