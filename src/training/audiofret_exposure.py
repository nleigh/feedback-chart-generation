"""Fixed supervised-note exposure for paired detector-context experiments."""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Any

DETECTOR_ANALYSIS_MIN_SEC = 0.06


def validate_detector_context_cache(
    caches: list[dict[str, Any]], *, analysis_min_duration: float
) -> None:
    """Reject stale analysis policy and matched-only MuScriptor feature caches."""
    if analysis_min_duration != DETECTOR_ANALYSIS_MIN_SEC:
        raise ValueError("Detector-context caches require a 0.06 s analysis minimum")
    unmatched_by_split = {"train": 0, "val": 0}
    for song in caches:
        notes = song["ext_notes"]
        if len(notes) != song["muscriptor_generated_events"]:
            raise ValueError(
                f"MuScriptor detector context dropped for {song['song_id']}"
            )
        if song["mels_ext"] is not None:
            unmatched_by_split[song["split"]] += sum(
                not has_fingering(note) for note in notes
            )
    for split, count in unmatched_by_split.items():
        if count == 0:
            raise ValueError(
                f"MuScriptor {split} cache has no unmatched detector notes"
            )


def require_unmatched_training_windows(chunks: list[dict[str, Any]]) -> None:
    """Require unmatched MuScriptor events in the actual training selection."""
    for chunk in chunks:
        if chunk["source"] == "ext" and any(
            not has_fingering(note) for note in chunk_notes(chunk)
        ):
            return
    raise ValueError("Selected training windows have no unmatched MuScriptor notes")


def has_fingering(note: dict[str, Any]) -> bool:
    """Return whether both reference fingering coordinates are known."""
    return note.get("string") is not None and note.get("fret") is not None


def chunk_notes(chunk: dict[str, Any]) -> list[dict[str, Any]]:
    """Return original detector events belonging to a cached window."""
    key = {"gt": "gt_notes", "noisy": "noisy_notes", "ext": "ext_notes"}[
        chunk["source"]
    ]
    return chunk["song"][key][chunk["start"] : chunk["end"]]


def fixed_target_window(
    notes: list[dict[str, Any]], start: int, end: int, targets: int
) -> tuple[int, int] | None:
    """Retain exactly the requested targets without cutting an onset cluster."""
    if targets < 1:
        raise ValueError("Supervised-note budget must be positive")
    known = [i for i in range(start, end) if has_fingering(notes[i])]
    if len(known) < targets:
        return None
    stop = known[targets] if len(known) > targets else end
    if stop < len(notes) and (
        float(notes[stop]["start"]) - float(notes[stop - 1]["start"]) < 0.02
    ):
        return None
    return start, stop


def balance_training_chunks(
    chunks: list[dict[str, Any]], total: int, seed: int
) -> list[dict[str, Any]]:
    """Select equal source quotas without replacement or silent shortfalls."""
    sources = ("gt", "noisy", "ext")
    if total < 3 or total % 3:
        raise ValueError("Balanced chunk budget must be a positive multiple of three")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        groups[chunk["source"]].append(chunk)
    quota = total // 3
    selected: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for source in sources:
        pool = sorted(
            groups[source],
            key=lambda c: (c["song"]["song_id"], c["start"], c["end"]),
        )
        if len(pool) < quota:
            raise ValueError(f"Insufficient {source} supervised windows for quota")
        selected.extend(pool[i] for i in sorted(rng.sample(range(len(pool)), quota)))
    return selected


def exposure_summary(chunks: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Count actual window presentations, including overlapping target repeats."""
    result: dict[str, dict[str, int]] = {}
    for chunk in chunks:
        row = result.setdefault(
            chunk["source"],
            {"chunks": 0, "known_notes": 0, "context_notes": 0, "target_free": 0},
        )
        notes = chunk_notes(chunk)
        known = sum(has_fingering(n) for n in notes)
        row["chunks"] += 1
        row["known_notes"] += known
        row["context_notes"] += len(notes)
        row["target_free"] += int(known == 0)
    return result
