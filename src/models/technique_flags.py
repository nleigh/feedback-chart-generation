"""Shared compact articulation vocabulary for FeedPak readers and writers."""

from __future__ import annotations

from typing import Any

TECHNIQUE_FLAGS = {
    "hammer_on": "ho",
    "pull_off": "po",
    "harmonic": "hm",
    "harmonic_pinch": "hp",
    "palm_mute": "pm",
    "mute": "mt",
    "tremolo": "tr",
    "accent": "ac",
    "tap": "tp",
    "link_next": "ln",
    "vibrato": "vb",
    "fret_hand_mute": "fhm",
    "pluck": "plk",
    "slap": "slp",
    "ignore": "ig",
}


def expanded_techniques(note: dict[str, Any]) -> list[str]:
    """Decode compact-only events while preserving explicit labels and order."""
    labels = list(note.get("techniques") or [])
    for name, key in TECHNIQUE_FLAGS.items():
        if note.get(key) and name not in labels:
            labels.append(name)
    if note.get("sl") is not None and "slide" not in labels:
        labels.append("slide")
    if (note.get("bn") or note.get("bnv")) and "bend" not in labels:
        labels.append("bend")
    return labels
