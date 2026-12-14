"""Annotation-derived note starts, distinct from sustained string occupancy."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.models.chart import CanonicalNote
from src.training.label_generator import _round_half_away_from_zero

NOTE_ONSET_CONTRACT_VERSION = "canonical-note-start-frames-v1"


def create_note_onset_targets(
    notes: list[dict[str, Any] | CanonicalNote],
    num_frames: int,
    hop_length_seconds: float,
    *,
    report: dict[str, Any] | None = None,
) -> np.ndarray:
    """Create full-recording binary (frames, 6) note-start targets.

    Use canonical string indices and frets 0 through 19. Round absolute onsets
    to the nearest frame, ties away from zero, clamping an admitted tail onset
    to the final frame. Starts outside [0, frames * hop) are excluded even if
    their sustain intersects the recording. Slice the returned array to obtain
    training windows; never shift or clip reference events to window starts.

    Every reference event is considered independently, including repeated frets
    and legato. Events on the same string in the same frame share one positive
    cell; the report counts those collisions. Targets do not identify picking.
    """
    if (
        isinstance(num_frames, bool)
        or not isinstance(num_frames, int)
        or num_frames <= 0
    ):
        raise ValueError("num_frames must be a positive integer")
    if (
        isinstance(hop_length_seconds, bool)
        or not isinstance(hop_length_seconds, (int, float))
        or not math.isfinite(hop_length_seconds)
        or hop_length_seconds <= 0
        or not math.isfinite(num_frames * hop_length_seconds)
    ):
        raise ValueError("Frame duration and recording end must be finite and positive")
    targets = np.zeros((num_frames, 6), dtype=np.int8)
    stats: dict[str, Any] = {
        "contract_version": NOTE_ONSET_CONTRACT_VERSION,
        "num_frames": num_frames,
        "hop_length_seconds": hop_length_seconds,
        "input_events": len(notes),
        "admitted_events": 0,
        "positive_cells": 0,
        "same_frame_collisions": 0,
        "tail_clamped_events": 0,
        "excluded_events": 0,
        "exclusions": {
            "invalid_note": 0,
            "unsupported_fret": 0,
            "outside_recording": 0,
        },
    }
    for raw in notes:
        try:
            mapped = CanonicalNote.map_aliases(
                raw.model_dump() if isinstance(raw, CanonicalNote) else raw
            )
            start = float(mapped["t"])
            note = CanonicalNote.model_validate({**mapped, "t": max(0.0, start)})
            if not math.isfinite(start + note.d):
                raise ValueError("Invalid interval")
        except (ValueError, TypeError, KeyError, OverflowError):
            stats["exclusions"]["invalid_note"] += 1
            continue
        if note.fret >= 20:
            stats["exclusions"]["unsupported_fret"] += 1
            continue
        if start < 0 or start >= num_frames * hop_length_seconds:
            stats["exclusions"]["outside_recording"] += 1
            continue
        frame = _round_half_away_from_zero(start / hop_length_seconds)
        if frame >= num_frames:
            frame = num_frames - 1
            stats["tail_clamped_events"] += 1
        stats["admitted_events"] += 1
        stats["same_frame_collisions"] += int(targets[frame, note.string])
        targets[frame, note.string] = 1
    stats["positive_cells"] = int(targets.sum())
    stats["excluded_events"] = sum(stats["exclusions"].values())
    if report is not None:
        report.clear()
        report.update(stats)
    return targets
