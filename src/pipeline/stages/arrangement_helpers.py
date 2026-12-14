"""Shared FeedPak arrangement conversion."""

from __future__ import annotations

from src.ml.tab_note_utils import serialize_feedback_arrangement_notes


def _serialize_notes_for_arr(
    notes: list[dict], open_midi: list[int] | tuple[int, ...], duration: float
) -> list[dict]:
    return serialize_feedback_arrangement_notes(
        notes, open_midi, duration=duration, include_layer=True
    )
