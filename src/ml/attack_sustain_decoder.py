"""Experimental exclusive decoding with separate entry and sustain thresholds."""

from __future__ import annotations

import math
import numpy as np

from src.ml.crnn_postprocessor import FRAME_DURATION
from src.ml.exclusive_decoder import decode_exclusive
from src.models.playability import validate_string_intervals


def decode_attack_sustain(
    probabilities: np.ndarray, attack_threshold: float, sustain_threshold: float = 0.5
) -> list[dict]:
    """Start on the first strong frame, retaining subsequent weaker sustain.

    Winner changes and sub-sustain frames end each segment. A later strong
    frame never backdates an attack. Equal thresholds reproduce the exclusive
    decoder with no gap merging. This function is not wired into production.
    """
    for threshold in (attack_threshold, sustain_threshold):
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0 < threshold <= 1
        ):
            raise ValueError("Thresholds must be finite probabilities above zero")
    if attack_threshold < sustain_threshold:
        raise ValueError("Attack threshold must not be below sustain threshold")
    baseline = decode_exclusive(probabilities, sustain_threshold, 0)
    if attack_threshold == sustain_threshold:
        return baseline
    result = []
    for note in baseline:
        start = int(math.floor(note["time"] / FRAME_DURATION + 0.5))
        end = int(math.floor((note["time"] + note["sus"]) / FRAME_DURATION + 0.5))
        values = probabilities[start:end, note["string"], note["fret"]]
        strong = np.flatnonzero(values >= attack_threshold)
        if not len(strong):
            continue
        first = start + int(strong[0])
        updated = dict(note)
        updated["time"] = round(first * FRAME_DURATION, 4)
        updated["sus"] = round(round(end * FRAME_DURATION, 4) - updated["time"], 4)
        updated["confidence"] = round(
            float(probabilities[first, note["string"], note["fret"]]), 4
        )
        result.append(updated)
    result.sort(key=lambda n: (n["time"], n["string"], n["fret"]))
    validate_string_intervals(result)
    return result


def decode_onset_supported_attack(
    probabilities: np.ndarray,
    onsets: np.ndarray,
    attack_threshold: float = 0.6,
    sustain_threshold: float = 0.5,
    onset_threshold: float = 0.9,
) -> list[dict]:
    """Retain a weak segment's original start when its onset head supports it.

    Support is the same-string maximum within one frame of the original start.
    Other segments use the delayed strong attack. Winner boundaries and tails
    remain unchanged; references never participate in the decision.
    """
    strong_notes = decode_attack_sustain(
        probabilities, attack_threshold, sustain_threshold
    )
    if (
        onsets.shape != (len(probabilities), 6)
        or not np.isfinite(onsets).all()
        or np.any((onsets < 0) | (onsets > 1))
        or isinstance(onset_threshold, bool)
        or not isinstance(onset_threshold, (int, float))
        or not math.isfinite(onset_threshold)
        or not 0 < onset_threshold <= 1
    ):
        raise ValueError("Require aligned onset probabilities and a valid threshold")
    if attack_threshold == sustain_threshold:
        return strong_notes
    strong_by_end = {
        (n["string"], n["fret"], round((n["time"] + n["sus"]) / FRAME_DURATION)): n
        for n in strong_notes
    }
    result = []
    for note in decode_exclusive(probabilities, sustain_threshold, 0):
        frame = int(math.floor(note["time"] / FRAME_DURATION + 0.5))
        support = onsets[
            max(0, frame - 1) : min(len(onsets), frame + 2), note["string"]
        ]
        if support.max() >= onset_threshold:
            result.append(note)
        else:
            key = (
                note["string"],
                note["fret"],
                round((note["time"] + note["sus"]) / FRAME_DURATION),
            )
            if key in strong_by_end:
                result.append(strong_by_end[key])
    result.sort(key=lambda n: (n["time"], n["string"], n["fret"]))
    validate_string_intervals(result)
    return result
