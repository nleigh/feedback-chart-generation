from __future__ import annotations

from src.models.technique_flags import TECHNIQUE_FLAGS

import json
import statistics

from src.models.playability import validate_string_intervals
from src.models.chart import CanonicalNote, normalize_note_coordinates

# Standard E tuning: open-string MIDI note per string index
# String 0 (low E) = 40, String 1 (A) = 45, ..., String 5 (high E) = 64
STANDARD_E_TUNING = [40, 45, 50, 55, 59, 64]
NOTE_NAMES_SHARP = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def midi_to_note_name(midi: int) -> str:
    """Convert an integer MIDI pitch number to a sharp note name with octave."""
    octave = (int(midi) // 12) - 1
    return f"{NOTE_NAMES_SHARP[int(midi) % 12]}{octave}"


def _normalize_beat_times(
    times: list[float],
    *,
    min_bpm: float = 70.0,
) -> tuple[list[float], float]:
    """Subdivide half-time or sparse beat tracks by powers of two to meet ``min_bpm``."""
    diffs = [
        times[idx + 1] - times[idx]
        for idx in range(len(times) - 1)
        if times[idx + 1] > times[idx]
    ]
    if not diffs:
        return times, 0.5
    median_step = float(statistics.median(diffs))
    if min_bpm <= 0.0:
        return times, median_step
    max_step = 60.0 / float(min_bpm)
    subdiv = 1
    while median_step / subdiv > max_step + 1e-9 and subdiv < 32:
        subdiv *= 2
    if subdiv == 1:
        return times, median_step
    expanded: list[float] = []
    for idx in range(len(times) - 1):
        t0 = times[idx]
        t1 = times[idx + 1]
        expanded.append(t0)
        span = t1 - t0
        if span > 0.0:
            for k in range(1, subdiv):
                expanded.append(t0 + (span * k) / subdiv)
    expanded.append(times[-1])
    return expanded, median_step / subdiv


def build_beat_grid(
    beat_times: list[float] | None = None,
    *,
    bpm: float = 120.0,
    duration: float = 0.0,
    beats_per_measure: int = 4,
    min_bpm: float = 70.0,
) -> list[dict[str, float | int]]:
    """Build FeedBack-compatible beat grid entries with 1-indexed measure downbeats."""
    times: list[float] = []
    if beat_times:
        times = sorted(float(t) for t in beat_times if float(t) >= 0.0)
        if len(times) >= 2:
            times, step = _normalize_beat_times(times, min_bpm=min_bpm)
        else:
            effective_bpm = max(20.0, float(bpm))
            if min_bpm > 0.0:
                while effective_bpm < min_bpm:
                    effective_bpm *= 2.0
            step = 60.0 / effective_bpm
        if times and times[0] > 0.25:
            prefix: list[float] = []
            cur = times[0] - step
            while cur >= 0.0:
                prefix.append(cur)
                cur -= step
            times = list(reversed(prefix)) + times
        if times and duration > 0.0 and times[-1] + step < duration:
            cur = times[-1] + step
            while cur <= duration + step:
                times.append(cur)
                cur += step
    elif duration > 0.0:
        effective_bpm = max(20.0, float(bpm))
        if min_bpm > 0.0:
            while effective_bpm < min_bpm:
                effective_bpm *= 2.0
        step = 60.0 / effective_bpm
        t = 0.0
        while t <= duration + step:
            times.append(t)
            t += step
    if not times:
        return []
    beats_per_bar = max(1, int(beats_per_measure))
    grid: list[dict[str, float | int]] = []
    measure = 1
    for idx, t in enumerate(times):
        if idx % beats_per_bar == 0:
            grid.append({"time": round(float(t), 4), "measure": measure})
            measure += 1
        else:
            grid.append({"time": round(float(t), 4), "measure": -1})
    return grid


def serialize_arrangement(
    notes: list[dict],
    *,
    open_string_midi: list[int] | None = None,
    beats: list[dict] | None = None,
    anchors: list[dict] | None = None,
    sections: list[dict] | None = None,
    bpm: float = 120.0,
    beats_per_measure: int = 4,
) -> str:
    """Serialize a list of note dicts to JSON with expectedMidi calculated.

    Iterates through the notes and adds an ``expectedMidi`` key to each note
    based on the supplied effective open pitches, or standard E by default.
    The open-string MIDI for the note's string
    is added to the fret value to produce the absolute MIDI note number.
    Emits ``t``, ``s``, and ``f`` for FeedBack's wire reader alongside the
    pipeline's descriptive keys. Times and sustains remain in seconds.

    Parameters
    ----------
    notes:
        List of note dictionaries, each containing at least ``time``, ``sus``,
        ``string``, and ``fret`` keys.
    open_string_midi:
        Six effective open pitches including tuning and capo. Defaults to
        standard E. Frets must be relative to these effective open pitches.

    Returns
    -------
    JSON string of the annotated notes list.

    Examples
    --------
    >>> notes = [{"time": 0.0, "sus": 0.5, "string": 0, "fret": 5}]
    >>> json_str = serialize_arrangement(notes)
    """
    pitches = STANDARD_E_TUNING if open_string_midi is None else open_string_midi
    if len(pitches) != 6 or any(
        isinstance(p, bool) or not isinstance(p, int) or not 0 <= p <= 127
        for p in pitches
    ):
        raise ValueError("Expected six integer effective open MIDI pitches")
    serialized_notes = []

    for note in notes:
        note_copy = normalize_note_coordinates(note)
        note_copy["expectedMidi"] = pitches[note_copy["string"]] + note_copy["fret"]
        if note_copy["expectedMidi"] > 127:
            raise ValueError("Resulting note pitch exceeds the MIDI range")
        note_copy["noteName"] = midi_to_note_name(note_copy["expectedMidi"])
        note_copy["t"] = note_copy["time"]
        note_copy["s"] = note_copy["string"]
        note_copy["f"] = note_copy["fret"]

        canonical = CanonicalNote.model_validate(note_copy)
        for technique, wire_key in TECHNIQUE_FLAGS.items():
            if technique in canonical.techniques:
                note_copy[wire_key] = True
        if canonical.bend_value is not None:
            note_copy["bn"] = canonical.bend_value
        if canonical.bend_points:
            note_copy["bnv"] = [
                {"t": point.t - canonical.t, "v": point.v}
                for point in canonical.bend_points
            ]
        if canonical.slide_to_fret is not None:
            note_copy["sl"] = canonical.slide_to_fret

        serialized_notes.append(note_copy)

    validate_string_intervals(serialized_notes)
    payload: dict[str, object] = {"notes": serialized_notes}
    if beats is not None:
        payload["beats"] = beats
    elif serialized_notes:
        max_end = max(
            float(n["time"]) + float(n.get("sus", 0.0)) for n in serialized_notes
        )
        payload["beats"] = build_beat_grid(
            bpm=bpm,
            duration=max_end,
            beats_per_measure=beats_per_measure,
        )
    if anchors is not None:
        payload["anchors"] = anchors
    if sections is not None:
        payload["sections"] = sections
    return json.dumps(payload)


def serialize_lyrics(syllables: list[dict]) -> str:
    """Serialize a list of lyric syllables to JSON.

    Parameters
    ----------
    syllables:
        List of syllable dictionaries, each containing at least ``t`` (time),
        ``d`` (duration), and ``w`` (word/syllable) keys.

    Returns
    -------
    JSON string of the lyrics list.
    """
    serialized_lyrics = []

    for syll in syllables:
        syll_copy = dict(syll)
        syll_copy["time"] = float(syll.get("t", syll.get("time", 0.0)))
        syll_copy["length"] = float(syll.get("d", syll.get("length", 0.0)))
        syll_copy["lyric"] = str(syll.get("w", syll.get("lyric", "")))

        # Remove original short keys if they exist, but prefer the standard mapping
        if "t" in syll_copy:
            del syll_copy["t"]
        if "d" in syll_copy:
            del syll_copy["d"]
        if "w" in syll_copy:
            del syll_copy["w"]

        serialized_lyrics.append(syll_copy)

    return json.dumps({"lyrics": serialized_lyrics})


def serialize_notation(
    notes: list[dict],
    key_signature: str = "C",
    clef: str = "treble",
) -> str:
    """Serialize note events into FeedPak §7.6 staff score notation schema.

    Parameters
    ----------
    notes:
        List of note dicts containing pitch, duration, ties, and offset info.
    key_signature:
        Musical key signature (default: "C").
    clef:
        Clef symbol for staff notation (default: "treble").

    Returns
    -------
    str
        JSON string conforming to FeedPak §7.6 notation schema.
    """
    notation_events = []

    for note in notes:
        if "string" in note or "s" in note:
            canonical = CanonicalNote.model_validate(note)
            t, dur = canonical.t, canonical.d
            note = normalize_note_coordinates(note)
        else:
            mapped = CanonicalNote.map_aliases(note)
            interval = CanonicalNote.model_validate(
                {
                    **mapped,
                    "t": mapped.get("t", 0.0),
                    "d": mapped.get("d", 0.25),
                    "string": 0,
                    "fret": 0,
                }
            )
            t, dur = interval.t, interval.d
        if "expectedMidi" in note:
            midi = float(note["expectedMidi"])
        elif "midi" in note:
            midi = float(note["midi"])
        elif "string" in note and "fret" in note:
            string_idx = int(note["string"])
            fret = int(note["fret"])
            base_midi = (
                STANDARD_E_TUNING[string_idx]
                if 0 <= string_idx < len(STANDARD_E_TUNING)
                else 40
            )
            midi = float(base_midi + fret)
        else:
            midi = 60.0

        event = {
            "time": round(t, 4),
            "duration": round(dur, 4),
            "pitch": midi,
            "tie": bool(note.get("tie", False)),
        }
        notation_events.append(event)

    data = {
        "key_signature": key_signature,
        "clef": clef,
        "notes": notation_events,
    }
    return json.dumps(data, indent=2)


def serialize_timeline(
    measures: list[dict] | None = None,
    time_signatures: list[dict] | None = None,
    tempos: list[dict] | None = None,
) -> str:
    """Serialize measure bars, time signatures, and tempos into song_timeline.json.

    Parameters
    ----------
    measures:
        List of measure dicts (e.g. ``[{"bar": 1, "time": 0.0}]``).
    time_signatures:
        List of time signature dicts (e.g. ``[{"time": 0.0, "numerator": 4, "denominator": 4}]``).
    tempos:
        List of tempo dicts (e.g. ``[{"time": 0.0, "bpm": 120.0}]``).

    Returns
    -------
    str
        JSON string mapping measure bars, time signatures, and tempos.
    """
    timeline_data = {
        "measures": measures or [],
        "time_signatures": time_signatures
        or [{"time": 0.0, "numerator": 4, "denominator": 4}],
        "tempos": tempos or [{"time": 0.0, "bpm": 120.0}],
    }
    return json.dumps(timeline_data, indent=2)
