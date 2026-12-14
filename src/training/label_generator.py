"""Target label matrix generator for tablature transcription models."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.models.chart import CanonicalNote

NUM_STRINGS = 6
NUM_FRETS = 20
LABEL_CONTRACT_VERSION = "canonical-clipped-intervals-v3"


def _round_half_away_from_zero(value: float) -> int:
    if value >= 0:
        return int(math.floor(value + 0.5))
    return int(math.ceil(value - 0.5))


def create_binary_targets(
    notes: list[dict[str, Any] | CanonicalNote],
    num_frames: int,
    hop_length_seconds: float = 0.02,
    num_frets: int = NUM_FRETS,
    *,
    window_start_seconds: float = 0.0,
    report: dict[str, Any] | None = None,
) -> np.ndarray:
    """Rasterize canonical note intersections with a half-open audio window.

    Args:
        notes: Canonical notes or dictionaries using t/time and d/sus/sustain.
        num_frames: Positive number of frames in the output window.
        hop_length_seconds: Finite positive frame duration.
        num_frets: Number of modeled frets, 1 to 25; default remains 0 through 19.
        window_start_seconds: Absolute start of this audio window.
        report: Optional dictionary populated with version, counts and exclusions.

    Returns:
        An int8 array of shape (num_frames, 6, num_frets). Valid intersections
        use nearest-frame half-away rounding with a minimum one-frame extent.
        Entirely outside intervals never create boundary labels. Zero-duration
        events are included only when their onset lies inside the window.
    """
    if (
        isinstance(num_frames, bool)
        or not isinstance(num_frames, int)
        or num_frames <= 0
    ):
        raise ValueError("num_frames must be greater than 0 and an integer")
    if not math.isfinite(hop_length_seconds) or hop_length_seconds <= 0:
        raise ValueError("hop_length_seconds must be greater than 0 and finite")
    if (
        isinstance(num_frets, bool)
        or not isinstance(num_frets, int)
        or not 1 <= num_frets <= 25
    ):
        raise ValueError("num_frets must be greater than 0 and an integer at most 25")
    if not math.isfinite(window_start_seconds) or window_start_seconds < 0:
        raise ValueError("window_start_seconds must be finite and non-negative")
    window_end = window_start_seconds + num_frames * hop_length_seconds
    if not math.isfinite(window_end):
        raise ValueError("Audio window end must be finite")
    targets = np.zeros((num_frames, NUM_STRINGS, num_frets), dtype=np.int8)
    stats: dict[str, Any] = {
        "contract_version": LABEL_CONTRACT_VERSION,
        "num_frets": num_frets,
        "num_frames": num_frames,
        "hop_length_seconds": hop_length_seconds,
        "window_start_seconds": window_start_seconds,
        "input_notes": len(notes),
        "labeled_notes": 0,
        "clipped_notes": 0,
        "excluded_notes": 0,
        "exclusions": {"invalid_note": 0, "unsupported_fret": 0, "outside_window": 0},
    }
    for raw in notes:
        try:
            mapped = CanonicalNote.map_aliases(
                raw.model_dump() if isinstance(raw, CanonicalNote) else raw
            )
            if not isinstance(mapped, dict):
                raise ValueError("Note must be a mapping")
            if any(
                isinstance(mapped.get(key), bool)
                for key in ("t", "d", "string", "fret")
            ):
                raise ValueError("Boolean note coordinates are invalid")
            start = float(mapped["t"])
            duration = float(mapped.get("d", 0.0))
            end = start + duration
            if (
                not all(math.isfinite(v) for v in (start, duration, end))
                or duration < 0
            ):
                raise ValueError("Invalid note interval")
            canonical = CanonicalNote.model_validate(
                {**mapped, "t": max(0.0, start), "d": duration}
            )
        except (ValueError, TypeError, KeyError, OverflowError):
            stats["exclusions"]["invalid_note"] += 1
            continue
        if canonical.fret >= num_frets:
            stats["exclusions"]["unsupported_fret"] += 1
            continue
        outside = start >= window_end or (
            end <= window_start_seconds if duration else start < window_start_seconds
        )
        if outside:
            stats["exclusions"]["outside_window"] += 1
            continue
        clipped_start = max(start, window_start_seconds)
        clipped_end = min(end, window_end)
        if clipped_start != start or clipped_end != end:
            stats["clipped_notes"] += 1
        note = canonical.model_copy(
            update={
                "t": clipped_start - window_start_seconds,
                "d": clipped_end - clipped_start,
            }
        )
        start_frame = min(
            num_frames - 1, _round_half_away_from_zero(note.t / hop_length_seconds)
        )
        end_frame = min(
            num_frames,
            max(
                start_frame + 1,
                _round_half_away_from_zero((note.t + note.d) / hop_length_seconds),
            ),
        )
        targets[start_frame:end_frame, note.string, note.fret] = 1
        stats["labeled_notes"] += 1
    stats["excluded_notes"] = sum(stats["exclusions"].values())
    if report is not None:
        report.clear()
        report.update(stats)
    return targets


def compute_fret_coverage_statistics(
    notes: list[dict[str, Any]],
    num_frets: int = NUM_FRETS,
) -> dict[str, Any]:
    """Compute fret distribution and count notes beyond the supported fret range.

    Parameters
    ----------
    notes : list[dict[str, Any]]
        List of parsed note dictionaries.
    num_frets : int, optional
        Supported maximum number of frets (default 20 for frets 0-19).

    Returns
    -------
    dict[str, Any]
        Dictionary with total notes, in-range count, dropped count,
        and per-fret histogram.
    """
    total_notes = len(notes)
    fret_counts: dict[int, int] = {}
    dropped_notes = 0

    for note in notes:
        fret = int(note.get("fret", 0))
        fret_counts[fret] = fret_counts.get(fret, 0) + 1
        if fret < 0 or fret >= num_frets:
            dropped_notes += 1

    in_range_notes = total_notes - dropped_notes
    coverage_pct = (in_range_notes / total_notes * 100.0) if total_notes > 0 else 100.0

    return {
        "total_notes": total_notes,
        "in_range_notes": in_range_notes,
        "dropped_notes": dropped_notes,
        "coverage_percentage": coverage_pct,
        "fret_counts": fret_counts,
        "max_fret_observed": max(fret_counts.keys()) if fret_counts else 0,
    }
