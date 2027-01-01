"""Compatibility imports for note accessors and FeedPak writers."""

from __future__ import annotations

from src.models.note_events import (
    STANDARD_OPEN_MIDI as STANDARD_OPEN_MIDI,
    clip_note_bend as clip_note_bend,
    clip_shortened_note_bend as clip_shortened_note_bend,
    enforce_capo_physical_fret_limit as enforce_capo_physical_fret_limit,
    finalize_arrangement_notes as finalize_arrangement_notes,
    match_notes_f1 as match_notes_f1,
    note_dur as note_dur,
    note_fret as note_fret,
    note_pitch as note_pitch,
    note_string as note_string,
    note_time as note_time,
    sanitize_note_bend_points as sanitize_note_bend_points,
    sanitize_post_fingering_techniques as sanitize_post_fingering_techniques,
    set_time_dur_sf as set_time_dur_sf,
)
from src.packaging.feedpak_writer import (
    _NoAliasSafeDumper as _NoAliasSafeDumper,
    dump_feedpak_yaml as dump_feedpak_yaml,
    serialize_feedback_arrangement_notes as serialize_feedback_arrangement_notes,
    write_validated_feedpak as write_validated_feedpak,
)
