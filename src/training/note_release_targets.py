"""Full-recording release supervision from explicit note intervals."""

from __future__ import annotations

import math
from typing import Any
import numpy as np
from src.models.chart import CanonicalNote
from src.training.label_generator import _round_half_away_from_zero

NOTE_RELEASE_CONTRACT_VERSION = "canonical-note-release-frames-v1"


def create_note_release_targets(
    notes: list[dict[str, Any] | CanonicalNote],
    num_frames: int,
    hop_length_seconds: float,
    *,
    report: dict[str, Any] | None = None,
) -> np.ndarray:
    """Create binary (frames, 6) release pulses before slicing training windows.

    Admit positive-duration canonical notes at frets 0..19 whose release is
    strictly inside the recording and rounds to an existing frame. Use nearest
    frame, ties away from zero. Never clip endpoints or clamp a tail pulse.
    Adjacent notes retain distinct release events even during continuous string
    occupancy. Multiple releases at one string/frame share a pulse and are
    counted. Invalid and unrepresentable events remain explicit in the report.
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
    end = num_frames * hop_length_seconds
    targets = np.zeros((num_frames, 6), dtype=np.int8)
    stats = {
        "contract_version": NOTE_RELEASE_CONTRACT_VERSION,
        "num_frames": num_frames,
        "hop_length_seconds": hop_length_seconds,
        "input_events": len(notes),
        "admitted_events": 0,
        "positive_cells": 0,
        "same_frame_collisions": 0,
        "excluded_events": 0,
        "exclusions": {
            k: 0
            for k in [
                "invalid_note",
                "unsupported_fret",
                "zero_duration",
                "outside_recording",
                "right_censored",
                "rounded_outside_recording",
            ]
        },
    }
    for raw in notes:
        try:
            note = CanonicalNote.model_validate(
                raw.model_dump() if isinstance(raw, CanonicalNote) else raw
            )
        except (ValueError, TypeError, OverflowError):
            stats["exclusions"]["invalid_note"] += 1
            continue
        release = note.t + note.d
        reason = None
        if note.fret >= 20:
            reason = "unsupported_fret"
        elif note.d == 0:
            reason = "zero_duration"
        elif note.t >= end:
            reason = "outside_recording"
        elif release >= end:
            reason = "right_censored"
        frame = (
            _round_half_away_from_zero(release / hop_length_seconds)
            if reason is None
            else None
        )
        if reason is None and frame >= num_frames:
            reason = "rounded_outside_recording"
        if reason:
            stats["exclusions"][reason] += 1
            continue
        stats["admitted_events"] += 1
        stats["same_frame_collisions"] += int(targets[frame, note.string])
        targets[frame, note.string] = 1
    stats["positive_cells"] = int(targets.sum())
    stats["excluded_events"] = sum(stats["exclusions"].values())
    if report is not None:
        report.clear()
        report.update(stats)
    return targets
