"""Diagnostic decoder inputs; generated context never becomes target labels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import torch

EXPLICIT_DECODER_NOTE_EVENTS = False
EXPLICIT_NOTE_EVENT_MODE_VERSION = "explicit-note-events-v1"

ExplicitNoteEvent = tuple[str, int] | tuple[str, int, int]


def decoder_context_inputs(
    labels: torch.Tensor,
    generated_targets: torch.Tensor,
    *,
    start_id: int,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compare pad versus generated unknown context with identical known history."""
    if labels.ndim != 2 or generated_targets.shape != labels.shape:
        raise ValueError("Generated targets must align exactly with decoder labels")
    if (generated_targets < 0).any():
        raise ValueError("Generated context must contain actual token IDs")
    padded = labels.clone().masked_fill(labels == -100, pad_id)
    filled = torch.where(labels == -100, generated_targets, labels)

    def shift(tokens: torch.Tensor) -> torch.Tensor:
        result = torch.full_like(tokens, start_id)
        result[:, 1:] = tokens[:, :-1]
        return result

    return shift(padded), shift(filled)


def build_explicit_note_event_plan(
    notes: Sequence[Mapping[str, Any]],
    *,
    open_string_pitches: Sequence[int] = (64, 59, 55, 50, 45, 40),
) -> list[ExplicitNoteEvent]:
    """Plan the opt-in explicit note-event decoder sequence (T-R26-2).

    Emits the ``NOTE_ON_PITCH<p> -> TAB<s,f> -> NOTE_OFF_PITCH<p>`` event plan
    described by arXiv:2607.26440 for small-corpus real-guitar fine-tuning
    experiments. Notes are ordered by onset (ties by pitch), each note yields
    exactly one ``("note_on", pitch)``, ``("tab", string, fret)``, and
    ``("note_off", pitch)`` triple, and every TAB coordinate must sound the
    announced pitch under the high-to-low open-string layout.

    Args:
        notes: Note mappings exposing ``start`` (or ``onset``), ``pitch``,
            ``string`` (1-indexed, high-to-low), and ``fret``.
        open_string_pitches: Open-string MIDI pitches ordered high-to-low.

    Returns:
        List of event tuples in decoding order.

    Raises:
        ValueError: If a note lacks coordinates, a string index is out of
            range, or the TAB coordinate does not sound the note pitch.
    """
    if len(open_string_pitches) < 6:
        raise ValueError("Open-string layout requires all six guitar strings")
    ordered = sorted(
        notes,
        key=lambda n: (
            float(n.get("start", n.get("onset", 0.0))),
            int(n["pitch"]),
        ),
    )
    plan: list[ExplicitNoteEvent] = []
    for note in ordered:
        pitch = int(note["pitch"])
        string = int(note["string"])
        fret = int(note["fret"])
        if not 1 <= string <= len(open_string_pitches):
            raise ValueError(f"String {string} outside the 1..6 TAB range")
        if not math.isfinite(float(note.get("start", note.get("onset", 0.0)))):
            raise ValueError("Note onsets must be finite")
        sounding = int(open_string_pitches[string - 1]) + fret
        if sounding != pitch:
            raise ValueError(
                f"TAB<{string},{fret}> sounds {sounding}, expected pitch {pitch}"
            )
        plan.append(("note_on", pitch))
        plan.append(("tab", string, fret))
        plan.append(("note_off", pitch))
    return plan
