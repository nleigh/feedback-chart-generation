"""Reference-independent note windows for acoustic analysis."""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import Any


def normalize_analysis_durations(
    notes: list[dict[str, Any]],
    minimum_sec: float = 0.06,
    *,
    time_key: str = "t",
    duration_key: str = "d",
    pitch_key: str = "midi",
) -> list[dict[str, Any]]:
    """Extend short analysis windows without crossing a repeated pitch attack.

    Original durations remain in ``original_duration_sec``. This analysis window
    does not establish the audible release time or authorize longer chart sustains.
    """
    if not math.isfinite(minimum_sec) or minimum_sec < 0:
        raise ValueError("Analysis minimum must be finite and nonnegative")
    result = [dict(note) for note in notes]
    attacks: dict[int, list[float]] = {}
    for note in result:
        attacks.setdefault(int(note[pitch_key]), []).append(float(note[time_key]))
    attacks = {pitch: sorted(set(times)) for pitch, times in attacks.items()}
    for note in result:
        onset = float(note[time_key])
        duration = float(note[duration_key])
        if not math.isfinite(onset) or not math.isfinite(duration) or duration <= 0:
            raise ValueError("Note times and positive durations must be finite")
        pitch = int(note[pitch_key])
        proposed = max(duration, minimum_sec)
        later = bisect_right(attacks[pitch], onset)
        if minimum_sec > 0 and later < len(attacks[pitch]):
            proposed = min(proposed, attacks[pitch][later] - onset)
        note.setdefault("original_duration_sec", duration)
        note[duration_key] = round(proposed, 6)
    return result
