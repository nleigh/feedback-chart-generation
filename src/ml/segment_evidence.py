"""Explicit, uncalibrated model evidence for final decoded note segments."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.ml.crnn_postprocessor import FRAME_DURATION
from src.models.chart import CanonicalNote

SEGMENT_EVIDENCE_VERSION = "final-segment-evidence-v1"


def describe_segments(
    notes: list[dict[str, Any]],
    frets: np.ndarray,
    onsets: np.ndarray,
    *,
    inherited_confidence_semantics: str,
) -> list[dict[str, Any]]:
    """Describe final note intervals without modifying notes or qualifying them.

    Coordinates use the serving frame duration and nearest-frame half-up
    rounding. End frames are exclusive. Positive sub-frame segments sample at
    least one frame. Only the decoder's 0.1 ms endpoint rounding excess is
    allowed beyond the recording; other out-of-range notes fail admission.
    Onset evidence uses the attack frame and a clipped radius-one window.
    Caller-supplied inherited confidence stays separate from measured evidence.
    """
    if inherited_confidence_semantics not in {
        "exclusive_attack_probability",
        "unspecified",
    }:
        raise ValueError("Unknown inherited confidence semantics")
    if (
        frets.ndim != 3
        or frets.shape[1:] != (6, 20)
        or not len(frets)
        or onsets.shape != (len(frets), 6)
        or any(
            not np.isfinite(v).all() or np.any((v < 0) | (v > 1))
            for v in (frets, onsets)
        )
    ):
        raise ValueError("Require finite aligned probability heads")
    result = []
    for index, raw in enumerate(notes):
        note = CanonicalNote.model_validate(raw)
        if (
            note.fret >= 20
            or note.d <= 0
            or note.t + note.d > len(frets) * FRAME_DURATION + 0.0001 + 1e-12
        ):
            raise ValueError("Note interval exceeds model evidence bounds")
        start = int(math.floor(note.t / FRAME_DURATION + 0.5))
        end = int(math.floor((note.t + note.d) / FRAME_DURATION + 0.5))
        end = max(start + 1, end)
        if start >= len(frets) or end > len(frets):
            raise ValueError("Note frame range exceeds model evidence bounds")
        inherited = raw.get("confidence")
        if inherited is not None and (
            isinstance(inherited, bool)
            or not isinstance(inherited, (int, float))
            or not math.isfinite(inherited)
            or not 0 <= inherited <= 1
        ):
            raise ValueError("Invalid inherited confidence")
        values = frets[start:end, note.string, note.fret]
        left, right = max(0, start - 1), min(len(frets), start + 2)
        result.append(
            {
                "version": SEGMENT_EVIDENCE_VERSION,
                "note_index": index,
                "note": {
                    "time": note.t,
                    "duration": note.d,
                    "string": note.string,
                    "fret": note.fret,
                },
                "frame_range": {
                    "start": start,
                    "end_exclusive": end,
                    "recording_frames": len(frets),
                    "frame_duration_seconds": FRAME_DURATION,
                    "rounding": "nearest_half_up",
                },
                "inherited_confidence": {
                    "value": inherited,
                    "semantics": inherited_confidence_semantics,
                },
                "final_attack_fret_probability": float(values[0]),
                "segment_fret_probability": {
                    "mean": float(np.mean(values, dtype=np.float64)),
                    "min": float(values.min()),
                    "max": float(values.max()),
                    "last": float(values[-1]),
                    "sample_count": len(values),
                },
                "onset_evidence": {
                    "attack_probability": float(onsets[start, note.string]),
                    "peak_probability": float(onsets[left:right, note.string].max()),
                    "window_start": left,
                    "window_end_exclusive": right,
                    "radius_frames": 1,
                },
                "calibrated_correctness_probability": False,
            }
        )
    return result
