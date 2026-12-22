"""Multi-track Guitar Pro 5 (.gp5) exporter via PyGuitarPro with cp1252-safe Unicode handling."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import importlib
import math
import re
import unicodedata
import tempfile
from pathlib import Path
from typing import Any

from src.ml.tab_note_utils import (
    STANDARD_OPEN_MIDI,
    note_dur,
    note_fret,
    note_string,
    note_time,
)
from src.models.chord_events import flatten_chord_notes
from src.models.technique_flags import expanded_techniques

_INVISIBLE_RE = re.compile(
    r"[\ufeff\u200b-\u200f\u202a-\u202e\u2060-\u2064\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)


def cp1252_safe(text: str) -> str:
    """Transliterate characters unsupported by GP5's cp1252 encoding so export never fails."""
    cleaned = _INVISIBLE_RE.sub("", text or "")
    out: list[str] = []
    for ch in cleaned:
        if ch.encode("cp1252", "ignore"):
            out.append(ch)
        else:
            norm = (
                unicodedata.normalize("NFKD", ch)
                .encode("cp1252", "ignore")
                .decode("cp1252")
            )
            out.append(norm or "?")
    return "".join(out)


def _read_gp5_events(track: Any) -> list[tuple[int, int, int, int]]:
    """Reconstruct each string's attack, end and pitch from parsed GP5 beats."""
    gp = importlib.import_module("guitarpro.models")
    events: list[tuple[int, int, int, int]] = []
    previous: dict[int, int] = {}
    cursor = 0
    for measure in track.measures:
        for beat in measure.voices[0].beats:
            if beat.status == gp.BeatStatus.empty:
                continue
            end = cursor + beat.duration.time
            for note in beat.notes:
                string = note.string
                pitch = track.strings[string - 1].value + note.value
                if note.type == gp.NoteType.tie:
                    if string not in previous:
                        raise ValueError("Orphan GP5 tie")
                    index = previous[string]
                    _, start, release, prior_pitch = events[index]
                    if release != cursor or prior_pitch != pitch:
                        raise ValueError("Broken GP5 tie")
                    events[index] = (string, start, end, pitch)
                elif note.type == gp.NoteType.normal:
                    previous[string] = len(events)
                    events.append((string, cursor, end, pitch))
            cursor = end
    return sorted(events)


def export_gp5(
    output_path: Path | str,
    arrangements: list[dict[str, Any]],
    *,
    beats: list[dict[str, Any]] | None = None,
    time_signatures: list[dict[str, Any]] | None = None,
    title: str = "Untitled",
    artist: str = "Unknown Artist",
    bpm: float = 120.0,
) -> dict[str, Any]:
    """Export one or more guitar/bass arrangements to a validated ``.gp5`` file."""
    try:
        guitarpro = importlib.import_module("guitarpro")
        gp = importlib.import_module("guitarpro.models")
    except ImportError as exc:
        raise ImportError(
            "PyGuitarPro is required for .gp5 export (install via `uv pip install PyGuitarPro`)."
        ) from exc

    song = gp.Song()
    song.title = cp1252_safe(title)
    song.artist = cp1252_safe(artist)
    song.tempo = max(40, min(240, int(round(bpm))))

    notes_all = [n for arr in arrangements for n in flatten_chord_notes(arr)]
    ends = [note_time(n) + max(0.001, note_dur(n)) for n in notes_all]
    if not all(map(math.isfinite, ends)):
        raise ValueError("Invalid GP5 note time")
    max_t = max(ends, default=4.0)
    pulses = sorted({float(b["time"]) for b in beats or [] if isinstance(b, dict)})
    downbeats = sorted(
        {
            float(b["time"])
            for b in beats or []
            if isinstance(b, dict) and int(b.get("measure", 0)) > 0
        }
    ) or [0.0]
    if not all(map(math.isfinite, downbeats)):
        raise ValueError("Invalid GP5 downbeat time")
    pickup = downbeats[0] > 0 and any(note_time(n) < downbeats[0] for n in notes_all)
    if pickup:
        downbeats.insert(0, 0.0)
    signatures = sorted(time_signatures or [], key=lambda event: float(event["time"]))
    explicit = None
    event_index = 0
    meters: list[tuple[int, int]] = []
    offsets = [0]
    while len(meters) < len(downbeats) - 1 or downbeats[-1] < max_t or not meters:
        index = len(meters)
        if index >= 65535:
            raise ValueError("Too many GP5 measures")
        start = downbeats[index]
        while (
            event_index < len(signatures)
            and float(signatures[event_index]["time"]) <= start + 0.0001
        ):
            event = signatures[event_index]
            event_index += 1
            num, den = event.get("ts") or (event["numerator"], event["denominator"])
            explicit = int(num), int(den)
            if not (1 <= explicit[0] <= 32 and explicit[1] in (1, 2, 4, 8, 16, 32)):
                raise ValueError("Unsupported GP5 time signature")
        meter = meters[-1] if len(meters) > int(pickup) else (4, 4)
        if pickup and index == 0:
            meter = (
                max(1, min(32, round((downbeats[1] - start) * song.tempo / 60))),
                4,
            )
        elif explicit:
            meter = explicit
        elif index + 1 < len(downbeats):
            count = bisect_left(pulses, downbeats[index + 1]) - bisect_left(
                pulses, start
            )
            if 2 <= count <= 16:
                meter = (count, 4)
        if index + 1 == len(downbeats):
            downbeats.append(start + 240 * meter[0] / (song.tempo * meter[1]))
        meters.append(meter)
        offsets.append(offsets[-1] + 32 * meter[0] // meter[1])
        if index:
            song.addMeasureHeader(gp.MeasureHeader(number=index + 1))
        header = song.measureHeaders[index]
        header.timeSignature.numerator, header.timeSignature.denominator.value = meter

    def position(seconds: float, *, attack: bool) -> int:
        bar = max(0, min(len(meters) - 1, bisect_right(downbeats, seconds) - 1))
        fraction = (seconds - downbeats[bar]) / (downbeats[bar + 1] - downbeats[bar])
        slots = offsets[bar + 1] - offsets[bar]
        return offsets[bar] + max(0, min(slots - int(attack), round(slots * fraction)))

    dur_table = [
        (32, 1, False),
        (24, 2, True),
        (16, 2, False),
        (12, 4, True),
        (8, 4, False),
        (6, 8, True),
        (4, 8, False),
        (3, 16, True),
        (2, 16, False),
        (1, 32, False),
    ]

    def _best_dur(slots: int) -> tuple[int, int, bool]:
        for k, val, dotted in dur_table:
            if k <= slots:
                return k, val, dotted
        return 1, 32, False

    song.tracks.clear()
    expected: list[list[tuple[int, int, int, int]]] = []
    for arr_idx, arr in enumerate(arrangements):
        role = str(arr.get("role", "lead")).strip().lower()
        is_bass = role == "bass"
        open_midi = list(
            arr.get("open_midi")
            or ([28, 33, 38, 43] if is_bass else list(STANDARD_OPEN_MIDI))
        )
        n_strings = 4 if is_bass else min(6, len(open_midi))
        open_midi = open_midi[:n_strings]

        track = gp.Track(song)
        track.number = arr_idx + 1
        track.name = cp1252_safe(str(arr.get("name") or role.title()))
        track.channel.instrument = 33 if is_bass else 29
        # Guitar Pro string 1 is highest pitch
        track.strings = [
            gp.GuitarString(i + 1, int(p)) for i, p in enumerate(reversed(open_midi))
        ]
        track.fretCount = 24
        track.measures = [gp.Measure(track, hdr) for hdr in song.measureHeaders]

        notes = sorted(flatten_chord_notes(arr), key=note_time)
        attacks: dict[int, dict[int, tuple[int, dict[str, Any]]]] = {}
        last_attack: dict[int, int] = {}
        for n in notes:
            string = n_strings - note_string(n)
            if not 1 <= string <= n_strings:
                continue
            onset = position(note_time(n), attack=True)
            slot = max(onset, last_attack.get(string, -1) + 1)
            if slot >= offsets[-1] or slot - onset > 2:
                continue
            release = max(slot + 1, position(note_time(n) + note_dur(n), attack=False))
            attacks.setdefault(slot, {})[string] = release, n
            last_attack[string] = slot
        starts = sorted(attacks)
        events = []
        following: dict[int, int] = {}
        for slot in reversed(starts):
            for string, (release, note) in attacks[slot].items():
                end = min(release, following.get(string, offsets[-1]))
                following[string] = slot
                pitch = open_midi[n_strings - string] + max(0, min(24, note_fret(note)))
                events.append((string, slot * 120, end * 120, pitch))
        expected.append(sorted(events))
        active: dict[int, tuple[int, dict[str, Any]]] = {}
        for m_idx, end in enumerate(offsets[1:]):
            voice = track.measures[m_idx].voices[0]
            voice.beats = []
            cur = offsets[m_idx]
            while cur < end:
                active = {
                    string: pair for string, pair in active.items() if pair[0] > cur
                }
                fresh = attacks.get(cur, {})
                active.update(fresh)
                next_idx = bisect_right(starts, cur)
                boundary = min(end, starts[next_idx]) if next_idx < len(starts) else end
                for release, _ in active.values():
                    boundary = min(boundary, release)
                k, val, dotted = _best_dur(boundary - cur)
                beat = gp.Beat(voice)
                beat.status = gp.BeatStatus.normal if active else gp.BeatStatus.rest
                for string, (_, n) in active.items():
                    gp_note = gp.Note(beat)
                    gp_note.string = string
                    gp_note.value = max(0, min(24, note_fret(n)))
                    gp_note.type = (
                        gp.NoteType.normal if string in fresh else gp.NoteType.tie
                    )
                    if string in fresh:
                        techs = set(expanded_techniques(n))
                        gp_note.effect.hammer = bool({"hammer_on", "pull_off"} & techs)
                        gp_note.effect.palmMute = "palm_mute" in techs
                        gp_note.effect.vibrato = "vibrato" in techs
                    beat.notes.append(gp_note)
                beat.duration = gp.Duration(value=val, isDotted=dotted)
                voice.beats.append(beat)
                cur += k
        song.tracks.append(track)

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        candidate = Path(tmp) / dest.name
        guitarpro.write(song, str(candidate))
        verified = guitarpro.parse(str(candidate))
        for index, (track, reference) in enumerate(
            zip(verified.tracks, expected, strict=True), 1
        ):
            if _read_gp5_events(track) != reference:
                raise ValueError(
                    f"GP5 track {index} changed attacks, tuning or tied releases"
                )
        candidate.replace(dest)
    total_notes = sum(
        sum(note.type == gp.NoteType.normal for note in b.notes)
        for tr in verified.tracks
        for m in tr.measures
        for v in m.voices
        for b in v.beats
        if b.status == gp.BeatStatus.normal
    )
    return {
        "path": str(dest),
        "tracks": len(verified.tracks),
        "measures": len(verified.measureHeaders),
        "notes": total_notes,
        "dropped_notes": len(notes_all) - total_notes,
    }
