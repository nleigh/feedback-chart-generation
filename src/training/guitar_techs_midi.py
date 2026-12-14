"""Strict, loss-preserving inspection of Guitar-TECHS per-string MIDI."""

from __future__ import annotations

import hashlib
import io
from typing import Any, Sequence

import mido

GUITAR_TECHS_MIDI_VERSION = "guitar-techs-named-string-midi-v1"
STRING_NAMES = ("e", "B", "G", "D", "A", "E")


def read_guitar_techs_midi(
    data: bytes, *, open_string_midi: Sequence[int]
) -> dict[str, Any]:
    """Read source notes without clipping, quantizing or correcting overlaps.

    Tuning must be supplied in canonical low-to-high string order. Named source
    tracks use high-to-low channels 0 through 5, independently validated against
    their names. Honor the global MIDI tempo map, preserve trailing clock time
    and reject ambiguous same-pitch pairing or unsupported expressive controls.
    Returned frets may be outside the model range; these events are retained and
    counted. Reading a file does not verify its tuning or admit it for scoring.
    """
    if (
        not isinstance(data, bytes)
        or not data
        or len(open_string_midi) != 6
        or any(
            isinstance(pitch, bool)
            or not isinstance(pitch, int)
            or not 0 <= pitch <= 127
            for pitch in open_string_midi
        )
    ):
        raise ValueError("Expected MIDI bytes and six explicit integer open pitches")
    try:
        midi = mido.MidiFile(file=io.BytesIO(data))
    except (EOFError, OSError, ValueError) as exc:
        raise ValueError("Invalid Guitar-TECHS MIDI file") from exc
    if midi.type != 1 or not 0 < midi.ticks_per_beat <= 32767:
        raise ValueError("Expected type-1 MIDI with positive PPQ timing")
    named = set()
    tempo_by_tick = {}
    for track in midi.tracks:
        names = [msg.name for msg in track if msg.type == "track_name"]
        channels = {msg.channel for msg in track if hasattr(msg, "channel")}
        string_names = [name for name in names if name in STRING_NAMES]
        if string_names:
            if len(names) != 1 or names[0] in named:
                raise ValueError("String tracks must have unique unambiguous names")
            name = names[0]
            named.add(name)
            if channels - {STRING_NAMES.index(name)}:
                raise ValueError("String track name and MIDI channel disagree")
        elif channels:
            raise ValueError("Channel events require a recognized string track")
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                if msg.tempo <= 0 or (
                    tick in tempo_by_tick and tempo_by_tick[tick] != msg.tempo
                ):
                    raise ValueError("Invalid or conflicting global tempo events")
                tempo_by_tick[tick] = msg.tempo
            if msg.type in ("control_change", "aftertouch", "polytouch", "sysex") or (
                msg.type == "pitchwheel" and msg.pitch != 0
            ):
                raise ValueError("Expressive MIDI controls require a separate contract")
    if named != set(STRING_NAMES):
        raise ValueError(
            "All six named string tracks are required, including empty ones"
        )
    active: dict[tuple[int, int], tuple[float, int, int]] = {}
    notes = []
    time = 0.0
    count = 0
    for msg in midi:
        time += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            key = (msg.channel, msg.note)
            if key in active:
                raise ValueError("Ambiguous overlapping same-pitch note-on")
            active[key] = (time, count, msg.velocity)
            count += 1
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if key not in active:
                raise ValueError("Unmatched note-off")
            start, source_index, velocity = active.pop(key)
            if time <= start:
                raise ValueError("Nonpositive note duration")
            string = 5 - msg.channel
            notes.append(
                {
                    "time": start,
                    "sus": time - start,
                    "string": string,
                    "fret": msg.note - open_string_midi[string],
                    "midi_pitch": msg.note,
                    "velocity": velocity,
                    "source_channel": msg.channel,
                    "source_track": STRING_NAMES[msg.channel],
                    "source_note_index": source_index,
                }
            )
    if active:
        raise ValueError("Unclosed note-on")
    notes.sort(key=lambda n: (n["time"], n["string"], n["source_note_index"]))
    overlaps = []
    for string in range(6):
        previous_end = -1.0
        for note in (n for n in notes if n["string"] == string):
            if note["time"] < previous_end - 1e-8:
                overlaps.append(previous_end - note["time"])
            previous_end = max(previous_end, note["time"] + note["sus"])
    return {
        "contract_version": GUITAR_TECHS_MIDI_VERSION,
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "open_string_midi": list(open_string_midi),
        "source_tuning_verified": False,
        "admitted_for_evaluation": False,
        "midi_end_seconds": time,
        "ticks_per_beat": midi.ticks_per_beat,
        "notes": notes,
        "audit": {
            "paired_notes": len(notes),
            "same_string_overlaps": len(overlaps),
            "maximum_overlap_seconds": max(overlaps, default=0.0),
            "unsupported_fret_events": sum(not 0 <= n["fret"] < 20 for n in notes),
        },
    }
