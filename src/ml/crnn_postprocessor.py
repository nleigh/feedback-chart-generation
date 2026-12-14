from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from src.models.playability import resolve_string_conflicts

from src.ml.crnn_transcriber import (
    HOP_LENGTH,
    SAMPLE_RATE,
)

FRAME_DURATION = HOP_LENGTH / SAMPLE_RATE


def _extract_notes_at_threshold(
    logits: np.ndarray,
    threshold: float,
) -> list[dict]:
    frames, strings, frets = logits.shape
    notes: list[dict] = []

    for string_idx in range(strings):
        for fret_idx in range(frets):
            timeline = logits[:, string_idx, fret_idx]
            peaks, properties = find_peaks(
                timeline, height=threshold, plateau_size=(1, None)
            )
            left_edges = properties.get("left_edges")

            for peak_i, peak_idx in enumerate(peaks):
                if left_edges is not None:
                    onset_frame = int(left_edges[peak_i])
                else:
                    onset_frame = int(peak_idx)
                confidence = float(timeline[onset_frame])

                end_frame = onset_frame
                for f in range(onset_frame + 1, frames):
                    if timeline[f] >= threshold:
                        end_frame = f
                    else:
                        break

                time = onset_frame * FRAME_DURATION
                sus = (end_frame - onset_frame + 1) * FRAME_DURATION

                notes.append(
                    {
                        "time": round(time, 4),
                        "string": string_idx,
                        "fret": fret_idx,
                        "sus": round(sus, 4),
                        "confidence": round(confidence, 4),
                    }
                )

    notes.sort(key=lambda n: (n["time"], n["string"], n["fret"]))
    return notes


def _merge_adjacent_notes(notes: list[dict], merge_gap_frames: int) -> list[dict]:
    """Merge same-pitch notes separated by a tiny sub-threshold gap.

    Bridges stutter from frame-level threshold crossings (e.g. single-frame
    dropouts) into one sustained note, keeping the first onset, the furthest
    end, and the highest confidence.
    """
    if merge_gap_frames <= 0 or len(notes) < 2:
        return notes
    grouped: dict[int, list[dict]] = {}
    for note in notes:
        grouped.setdefault(note["string"], []).append(note)
    merged: list[dict] = []
    for key in sorted(grouped):
        group = sorted(grouped[key], key=lambda n: n["time"])
        current = dict(group[0])
        for nxt in group[1:]:
            gap_frames = round(
                (nxt["time"] - (current["time"] + current["sus"])) / FRAME_DURATION
            )
            if nxt["fret"] == current["fret"] and gap_frames <= merge_gap_frames:
                end = max(current["time"] + current["sus"], nxt["time"] + nxt["sus"])
                current["sus"] = round(end - current["time"], 4)
                current["confidence"] = round(
                    max(current["confidence"], nxt["confidence"]), 4
                )
            else:
                merged.append(current)
                current = dict(nxt)
        merged.append(current)
    merged.sort(key=lambda n: (n["time"], n["string"], n["fret"]))
    return merged


def extract_notes_from_logits(
    logits: np.ndarray,
    threshold: float = 0.3,
    adaptive: bool = False,
    min_threshold: float = 0.25,
    use_biomechanical: bool = False,
    merge_gap_frames: int = 0,
) -> list[dict]:
    """Convert frame-wise string/fret probabilities into discrete note events.

    Iterates over each string, uses ``find_peaks`` to locate onsets above
    ``threshold``, then scans forward to compute sustain duration.

    Parameters
    ----------
    logits : np.ndarray
        3D array of shape ``(frames, 6, 20)`` with softmax probabilities.
    threshold : float
        Minimum probability to qualify as a note onset (default: 0.3).
    adaptive : bool
        If True and no notes are found at ``threshold``, progressively tests
        lower thresholds down to ``min_threshold`` (default: False).
    min_threshold : float
        Lower bound threshold when ``adaptive=True`` (default: 0.25).
    use_biomechanical : bool
        If True, applies BiomechanicalDecoder Viterbi optimization to
        resolve candidate string/fret fingerings (default: False).
    merge_gap_frames : int
        Bridge same-pitch notes separated by at most this many sub-threshold
        frames into one sustained note (default: 0, disabled).

    Returns
    -------
    list[dict]
        Notes sorted by onset time, each with keys ``time``, ``string``,
        ``fret``, ``sus``, and ``confidence``.
    """
    notes = _extract_notes_at_threshold(logits, threshold)
    if not notes and adaptive and min_threshold < threshold:
        candidate = round(threshold - 0.05, 4)
        while candidate >= min_threshold:
            candidate_notes = _extract_notes_at_threshold(logits, candidate)
            if candidate_notes:
                notes = candidate_notes
                break
            candidate = round(candidate - 0.05, 4)

    notes = resolve_string_conflicts(notes)
    if use_biomechanical and notes:
        from src.ml.biomechanical_decoder import BiomechanicalDecoder

        decoder = BiomechanicalDecoder()
        notes = decoder.optimize_note_sequence(notes)
    elif merge_gap_frames > 0 and notes:
        notes = _merge_adjacent_notes(notes, merge_gap_frames)

    return resolve_string_conflicts(notes)
