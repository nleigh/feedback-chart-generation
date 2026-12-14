"""Experimental confidence-margin filtering of competing unison events."""

from __future__ import annotations

import math
from typing import Any, Sequence

from src.models.chart import CanonicalNote


def filter_unisons(
    notes: list[dict[str, Any]],
    *,
    open_midi: Sequence[int],
    margin: float,
    weak_ceiling: float,
) -> list[dict[str, Any]]:
    """Retain strong unisons and remove only weak competitors of retained notes.

    Higher confidence wins; exact ties abstain. Missing confidence abstains.
    Suppression requires different strings, equal pitch, onsets within 50 ms,
    positive temporal overlap and a confidence advantage at least margin.
    The survivor must cover the weaker note's complete interval, so a shorter
    high-confidence attack cannot erase a separate sustained pitch. References
    are never inputs. Preserve original order and every retained note field.
    """
    if (
        len(open_midi) != 6
        or any(
            isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 127
            for v in open_midi
        )
        or any(
            isinstance(v, bool) or not math.isfinite(v) for v in (margin, weak_ceiling)
        )
        or not 0 < margin <= 1
        or not 0 <= weak_ceiling <= 1
    ):
        raise ValueError("Require explicit tuning and valid confidence policy")
    canonical = [CanonicalNote.model_validate(n) for n in notes]
    confidence = []
    for note in notes:
        value = note.get("confidence")
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError("Invalid note confidence")
        confidence.append(value)
    retained = []
    removed = set()
    for i in sorted(
        range(len(notes)),
        key=lambda k: -(confidence[k] if confidence[k] is not None else -1),
    ):
        note, score = canonical[i], confidence[i]
        suppress = False
        if score is not None and score < weak_ceiling and note.d > 0:
            for j in retained:
                other, stronger = canonical[j], confidence[j]
                if (
                    stronger is not None
                    and stronger - score >= margin
                    and note.string != other.string
                    and open_midi[note.string] + note.fret
                    == open_midi[other.string] + other.fret
                    and abs(note.t - other.t) <= 0.05 + 1e-12
                    and other.t <= note.t
                    and other.t + other.d >= note.t + note.d
                ):
                    suppress = True
                    break
        if suppress:
            removed.add(i)
        else:
            retained.append(i)
    return [dict(n) for i, n in enumerate(notes) if i not in removed]
