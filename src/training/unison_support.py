"""Reference support for nearby same-pitch events on different strings."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.models.chart import CanonicalNote
from src.training.pitch_event_metrics import compare_event_identity


def profile_unison_support(
    predictions: Sequence[Mapping[str, Any]],
    references: Sequence[Mapping[str, Any]],
    *,
    open_midi: Sequence[int],
    end_time: float,
) -> dict[str, Any]:
    """Partition pairs by local exact reference support within 50 milliseconds.

    Support is local existence, not globally allocated event matching. A
    reference may support multiple pairs. Both members use different strings,
    so support for both necessarily comes from distinct reference events.
    This diagnostic does not identify notes safe to delete.
    """
    identity = compare_event_identity(
        predictions, references, open_midi=open_midi, end_time=end_time
    )
    notes = sorted(
        (CanonicalNote.model_validate(dict(n)) for n in predictions),
        key=lambda n: n.t,
    )
    notes = [n for n in notes if n.t < end_time]
    refs = [CanonicalNote.model_validate(dict(n)) for n in references]
    refs = [n for n in refs if n.t < end_time]
    supported = [
        any(
            n.string == r.string and n.fret == r.fret and abs(n.t - r.t) <= 0.05 + 1e-12
            for r in refs
        )
        for n in notes
    ]
    counts = {"both_supported": 0, "one_supported": 0, "neither_supported": 0}
    pairs = []
    for i, note in enumerate(notes):
        for j in range(i + 1, len(notes)):
            other = notes[j]
            if other.t - note.t > 0.05 + 1e-12:
                break
            if note.string == other.string or (
                open_midi[note.string] + note.fret
                != open_midi[other.string] + other.fret
            ):
                continue
            category = ("neither_supported", "one_supported", "both_supported")[
                int(supported[i]) + int(supported[j])
            ]
            counts[category] += 1
            pairs.append(
                {
                    "category": category,
                    "midi_pitch": open_midi[note.string] + note.fret,
                    "members": [
                        {
                            "time": n.t,
                            "string": n.string,
                            "fret": n.fret,
                            "reference_supported": supported[k],
                        }
                        for k, n in ((i, note), (j, other))
                    ],
                }
            )
    expected = identity["cross_string_same_pitch_pairs_within_50ms"]
    if sum(counts.values()) != expected["predictions"]:
        raise ValueError("Pair partition does not reproduce identity diagnostic")
    return {
        "counts": counts,
        "prediction_pairs": expected["predictions"],
        "reference_pairs": expected["references"],
        "pairs": pairs,
    }
