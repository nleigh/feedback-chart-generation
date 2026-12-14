"""Explicit annotation-derived string/fret attack supervision."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np

from src.models.chart import CanonicalNote
from src.training.label_generator import _round_half_away_from_zero

NOTE_ATTACK_CONTRACT_VERSION = "canonical-string-fret-start-frames-v1"


def create_note_attack_targets(
    notes: list[dict[str, Any] | CanonicalNote],
    num_frames: int,
    hop_length_seconds: float,
    *,
    report: dict[str, Any] | None = None,
) -> np.ndarray:
    """Build full-recording binary (frames, 6, 20) annotated-start targets.

    Round absolute starts to the nearest frame, ties away from zero. Clamp only
    in-range tail starts. Slice complete targets for windows without introducing
    boundary attacks. Same-cell duplicates collapse; different frets retain
    separate positives. Receipts retain every input index and its disposition.
    These targets identify annotated starts, including legato, not picking.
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
    if not isinstance(notes, list):
        raise ValueError("Reference notes must be a list")
    targets = np.zeros((num_frames, 6, 20), dtype=np.int8)
    stats: dict[str, Any] = {
        "contract_version": NOTE_ATTACK_CONTRACT_VERSION,
        "num_frames": num_frames,
        "hop_length_seconds": hop_length_seconds,
        "input_events": len(notes),
        "admitted_events": 0,
        "positive_cells": 0,
        "duplicate_cell_events": 0,
        "different_fret_collision_groups": 0,
        "tail_clamped_events": 0,
        "excluded_events": 0,
        "exclusions": {
            "invalid_note": 0,
            "unsupported_fret": 0,
            "outside_recording": 0,
        },
        "events": [],
        "collision_groups": [],
    }
    groups: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for index, raw in enumerate(notes):
        receipt: dict[str, Any] = {"input_index": index}
        reason = None
        try:
            mapped = CanonicalNote.map_aliases(
                raw.model_dump() if isinstance(raw, CanonicalNote) else raw
            )
            start = float(mapped["t"])
            note = CanonicalNote.model_validate({**mapped, "t": max(0.0, start)})
            if not math.isfinite(start + note.d):
                raise ValueError("Invalid interval")
            receipt["note"] = {**note.model_dump(), "t": start}
            if note.fret >= 20:
                reason = "unsupported_fret"
            elif start < 0 or start >= num_frames * hop_length_seconds:
                reason = "outside_recording"
        except (ValueError, TypeError, KeyError, OverflowError):
            reason = "invalid_note"
        if reason is not None:
            stats["exclusions"][reason] += 1
            receipt.update(status="excluded", reason=reason)
        else:
            frame = _round_half_away_from_zero(start / hop_length_seconds)
            tail = frame >= num_frames
            frame = min(frame, num_frames - 1)
            duplicate = bool(targets[frame, note.string, note.fret])
            targets[frame, note.string, note.fret] = 1
            stats["admitted_events"] += 1
            stats["duplicate_cell_events"] += int(duplicate)
            stats["tail_clamped_events"] += int(tail)
            receipt.update(
                status="admitted",
                frame=frame,
                duplicate_cell=duplicate,
                tail_clamped=tail,
            )
            groups[frame, note.string].append({"input_index": index, "fret": note.fret})
        stats["events"].append(receipt)
    stats["positive_cells"] = int(targets.sum())
    stats["excluded_events"] = sum(stats["exclusions"].values())
    stats["collision_groups"] = [
        {"frame": frame, "string": string, "events": events}
        for (frame, string), events in sorted(groups.items())
        if len({event["fret"] for event in events}) > 1
    ]
    stats["different_fret_collision_groups"] = len(stats["collision_groups"])
    if report is not None:
        report.clear()
        report.update(stats)
    return targets
