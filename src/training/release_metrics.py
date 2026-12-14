"""Release errors on canonical one-to-one onset-matched note events."""

from __future__ import annotations

from collections import defaultdict, deque
import math
import statistics
from typing import Any, Mapping, Sequence

from src.models.chart import CanonicalNote
from src.training.event_metrics import score_note_event_onsets
from src.training.metrics import _match_sorted_onsets

RELEASE_METRIC_VERSION = "matched-note-release-v1"


def evaluate_matched_releases(
    predictions: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    *,
    end_time: float,
) -> dict[str, Any]:
    """Report signed release errors after exact string/fret onset matching.

    Match at 50 ms with maximum cardinality and minimum onset distance. Release
    times never influence assignment. Tied duplicate starts use input order.
    Exclude zero-duration pairs, then pairs reaching the observation endpoint.
    Keep original indices for reference-cohort comparisons without rematching.
    This conditional metric does not score unmatched notes or imply chart quality.
    """
    if isinstance(end_time, bool) or not math.isfinite(end_time) or end_time <= 0:
        raise ValueError("Require a finite positive observation endpoint")
    populations = []
    outside = []
    for raw in (predictions, references):
        values = [(i, CanonicalNote.model_validate(dict(n))) for i, n in enumerate(raw)]
        outside.append(sum(n.t >= end_time for _, n in values))
        populations.append([(i, n) for i, n in values if n.t < end_time])
    groups = []
    for values in populations:
        grouped = defaultdict(list)
        for i, n in values:
            grouped[(n.string, n.fret)].append((n.t, i, n))
        groups.append(grouped)
    pairs = []
    errors = []
    excluded = {"zero_duration": 0, "right_censored": 0}
    for key in sorted(groups[1]):
        queues = []
        times = []
        for grouped in groups:
            values = sorted(grouped.get(key, []), key=lambda v: (v[0], v[1]))
            queue = defaultdict(deque)
            for t, i, n in values:
                queue[t].append((i, n))
            queues.append(queue)
            times.append([t for t, _, _ in values])
        for pt, rt in _match_sorted_onsets(*times, 0.05 + 1e-12):
            pi, p = queues[0][pt].popleft()
            ri, r = queues[1][rt].popleft()
            reason = (
                "zero_duration"
                if p.d == 0 or r.d == 0
                else "right_censored"
                if p.t + p.d >= end_time or r.t + r.d >= end_time
                else None
            )
            error = p.t + p.d - (r.t + r.d)
            if reason:
                excluded[reason] += 1
            else:
                errors.append(error)
            pairs.append(
                {
                    "prediction_index": pi,
                    "reference_index": ri,
                    "release_error_seconds": None if reason else error,
                    "exclusion": reason,
                }
            )
    expected = score_note_event_onsets(
        [n.model_dump() for _, n in populations[0]],
        [n.model_dump() for _, n in populations[1]],
        tolerance_seconds=0.05,
    )
    if len(pairs) != expected["true_positives"]:
        raise ValueError("Release assignments differ from canonical onset score")
    return {
        "release_metric_version": RELEASE_METRIC_VERSION,
        "onset_tolerance_ms": 50,
        "matched_events": len(pairs),
        "eligible_release_pairs": len(errors),
        "excluded_pairs": excluded,
        "excluded_outside_window_predictions": outside[0],
        "excluded_outside_window_references": outside[1],
        "mean_signed_ms": statistics.fmean(errors) * 1000 if errors else None,
        "median_signed_ms": statistics.median(errors) * 1000 if errors else None,
        "mean_absolute_ms": statistics.fmean(abs(v) for v in errors) * 1000
        if errors
        else None,
        "early_over_50ms": sum(v < -0.05 - 1e-12 for v in errors),
        "within_50ms": sum(abs(v) <= 0.05 + 1e-12 for v in errors),
        "late_over_50ms": sum(v > 0.05 + 1e-12 for v in errors),
        "pairs": sorted(pairs, key=lambda v: v["reference_index"]),
    }
