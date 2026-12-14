from __future__ import annotations

import json
import logging
import math
import os
from typing import Any

from src.models.chart import normalize_note_coordinates

logger = logging.getLogger(__name__)
ALIGNMENT_CONTRACT_VERSION = "canonical-local-audio-windows-v2"
MAX_ALIGNMENT_WINDOWS = 100_000


def _seconds(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite seconds")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite seconds") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite seconds")
    return result


def align_audio_and_xml(
    notes: list[dict[str, Any]],
    total_duration: float,
    window_duration: float = 10.0,
    overlap: float = 2.0,
) -> list[dict[str, Any]]:
    """Clip canonical note intervals into bounded, half-open audio windows.

    Args:
        notes: Absolute source notes using any canonical coordinate aliases.
        total_duration: Nonnegative recording duration in seconds.
        window_duration: Positive window duration in seconds.
        overlap: Nonnegative overlap strictly smaller than the window duration.

    Returns:
        Versioned windows with local time/sus coordinates, absolute source onset
        and duration, and explicit carry-in flags. Empty recordings return no windows.

    Raises:
        ValueError: Coordinates or durations are invalid, or the requested window
            count exceeds MAX_ALIGNMENT_WINDOWS.
    """
    total_duration = _seconds(total_duration, "total_duration")
    window_duration = _seconds(window_duration, "window_duration")
    overlap = _seconds(overlap, "overlap")
    if total_duration < 0:
        raise ValueError("total_duration must be non-negative")
    if window_duration <= 0:
        raise ValueError("window_duration must be greater than 0")
    if overlap < 0:
        raise ValueError("overlap must be non-negative (>= 0)")
    if overlap >= window_duration:
        raise ValueError("overlap must be strictly less than window_duration")

    step = window_duration - overlap
    count = total_duration / step
    if not math.isfinite(count) or count > MAX_ALIGNMENT_WINDOWS:
        raise ValueError("Requested alignment exceeds MAX_ALIGNMENT_WINDOWS")
    source_notes = [normalize_note_coordinates(note) for note in notes]
    aligned_windows: list[dict[str, Any]] = []

    window_count = max(1, math.ceil(count)) if total_duration > 0 else 0
    for window_index in range(window_count):
        start_time = window_index * step
        if start_time >= total_duration:
            break
        end_time = min(start_time + window_duration, total_duration)
        window_notes: list[dict[str, Any]] = []
        for note in source_notes:
            note_time, sustain = note["time"], note["sus"]
            if sustain == 0:
                if not start_time <= note_time < end_time:
                    continue
                onset = offset = note_time
            else:
                onset = max(start_time, note_time)
                offset = min(end_time, note_time + sustain)
                if offset <= onset:
                    continue
            window_notes.append(
                {
                    **note,
                    "time": onset - start_time,
                    "time_local": onset - start_time,
                    "sus": offset - onset,
                    "source_time": note_time,
                    "source_duration": sustain,
                    "carry_in": note_time < start_time,
                }
            )

        aligned_windows.append(
            {
                "alignment_contract_version": ALIGNMENT_CONTRACT_VERSION,
                "window_index": window_index,
                "start_time": start_time,
                "end_time": end_time,
                "notes_count": len(window_notes),
                "notes": window_notes,
            }
        )

    return aligned_windows


def save_aligned_pairs(pairs: list[dict[str, Any]], output_json_path: str) -> None:
    """Save aligned audio/XML pairs to a JSON dataset file.

    Parameters
    ----------
    pairs:
        List of aligned window data pairs.
    output_json_path:
        File path where JSON dataset will be written.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_json_path)), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=2)
    logger.info(f"Saved {len(pairs)} aligned data pairs to {output_json_path}")
