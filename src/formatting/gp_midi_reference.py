"""Read articulation-aware review candidates from paired GP and MIDI exports."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
import math
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import mido

_QUARTERS = {
    "Whole": Fraction(4),
    "Half": Fraction(2),
    "Quarter": Fraction(1),
    "Eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
    "128th": Fraction(1, 32),
}
_MAX_INPUT_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class GuitarAttack:
    """An attack on the score's nominal grid, including unpitched dead strings."""

    quarter: Fraction
    bar: int
    string: int
    fret: int
    written_midi: int
    dead: bool
    palm_mute: bool


def _score(path: Path) -> ET.Element:
    with ZipFile(path) as archive:
        info = archive.getinfo("Content/score.gpif")
        if not 0 < info.file_size <= _MAX_INPUT_BYTES:
            raise ValueError("GP score exceeds the review size limit")
        xml = archive.read(info).decode("utf-8-sig")
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml:
        raise ValueError("GP score declares unsupported entities")
    return ET.fromstring(xml)


def _rhythm_length(rhythm: ET.Element) -> Fraction:
    base = rhythm.findtext("NoteValue", "")
    if base not in _QUARTERS:
        raise ValueError(f"Unsupported GP note value: {base}")
    duration = _QUARTERS[base]
    dot = rhythm.find("AugmentationDot")
    if dot is not None:
        count = int(dot.attrib["count"])
        if not 1 <= count <= 3:
            raise ValueError("Unsupported GP augmentation dot count")
        duration *= sum(Fraction(1, 2**i) for i in range(count + 1))
    tuplet = rhythm.find("PrimaryTuplet")
    if tuplet is not None:
        duration *= Fraction(int(tuplet.attrib["den"]), int(tuplet.attrib["num"]))
    return duration


def read_gp_guitar_attacks(path: Path, track_name: str) -> list[GuitarAttack]:
    """Read single-staff, straight-time six-string tablature from a GPIF score."""
    score = _score(path)
    if score.tag != "GPIF":
        raise ValueError("Expected a GPIF score")
    tracks = {track.attrib["id"]: track for track in score.findall("./Tracks/Track")}
    track_ids = score.findtext("./MasterTrack/Tracks", "").split()
    track_order = [tracks[track_id] for track_id in track_ids]
    selected = [t for t in track_order if t.findtext("Name", "").strip() == track_name]
    if len(selected) != 1:
        raise ValueError(f"Choose a unique GP track name: {track_name}")
    column = 0
    for track in track_order:
        staves = track.findall("./Staves/Staff")
        if track is selected[0]:
            break
        column += len(staves)
    if len(staves) != 1:
        raise ValueError("The selected guitar track must contain one staff")
    tuning = tuple(
        map(
            int,
            staves[0]
            .findtext('./Properties/Property[@name="Tuning"]/Pitches', "")
            .split(),
        )
    )
    if len(tuning) != 6 or any(not 0 < p <= 127 for p in tuning):
        raise ValueError("The selected GP track must have six-string guitar tuning")
    tables = {
        tag: {node.attrib["id"]: node for node in score.findall(f"./{tag}/*")}
        for tag in ("Bars", "Voices", "Beats", "Notes", "Rhythms")
    }
    result = []
    bar_start = Fraction(0)
    for number, bar in enumerate(score.findall("./MasterBars/MasterBar"), start=1):
        if any(
            bar.find(tag) is not None
            for tag in ("Repeat", "AlternateEndings", "Directions")
        ):
            raise ValueError("Expand GP repeats and navigation before pairing MIDI")
        if bar.findtext("TripletFeel", "NoTripletFeel") not in (
            "NoTripletFeel",
            "None",
        ):
            raise ValueError("Swing interpretation requires manual score alignment")
        measure = tables["Bars"][bar.findtext("Bars", "").split()[column]]
        numerator, denominator = map(int, bar.findtext("Time", "").split("/"))
        bar_length = Fraction(numerator * 4, denominator)
        for v in measure.findtext("Voices", "").split():
            if v == "-1":
                continue
            cursor = bar_start
            for beat_id in tables["Voices"][v].findtext("Beats", "").split():
                beat = tables["Beats"][beat_id]
                if beat.find("GraceNotes") is not None:
                    raise ValueError(
                        "Grace-note timing requires manual score alignment"
                    )
                for note_id in beat.findtext("Notes", "").split():
                    note = tables["Notes"][note_id]
                    tie = note.find("Tie")
                    if tie is not None and tie.get("destination") == "true":
                        continue
                    properties = {
                        prop.attrib["name"]: prop
                        for prop in note.findall("./Properties/Property")
                    }
                    string = int(properties["String"].findtext("String", ""))
                    fret = int(properties["Fret"].findtext("Fret", ""))
                    pitch = int(properties["Midi"].findtext("Number", ""))
                    if (
                        not 0 <= string < 6
                        or not 0 <= fret <= 36
                        or not 0 <= pitch <= 127
                    ):
                        raise ValueError("Invalid GP note coordinates")
                    result.append(
                        GuitarAttack(
                            cursor,
                            number,
                            string,
                            fret,
                            pitch,
                            note.find('./Properties/Property[@name="Muted"]/Enable')
                            is not None,
                            note.find('./Properties/Property[@name="PalmMuted"]/Enable')
                            is not None,
                        )
                    )
                rhythm_el = beat.find("Rhythm")
                if rhythm_el is None or "ref" not in rhythm_el.attrib:
                    raise ValueError(f"Missing Rhythm reference in bar {number}")
                cursor += _rhythm_length(tables["Rhythms"][rhythm_el.attrib["ref"]])
            if cursor != bar_start + bar_length:
                raise ValueError(f"Unexpected score beat count in bar {number}")
        bar_start += bar_length
    return sorted(result, key=lambda n: (n.quarter, n.string))


def compare_gp_midi(
    gp: Path,
    midi: Path,
    *,
    track_name: str,
    midi_track: int | None = None,
    tolerance_sec: float = 0.06,
) -> dict:
    """Pair score attacks to MIDI, withholding unmatched or ambiguous events."""
    if not math.isfinite(tolerance_sec) or not 0 < tolerance_sec <= 0.1:
        raise ValueError("MIDI matching tolerance must be within (0, 0.1] seconds")
    if midi.stat().st_size > _MAX_INPUT_BYTES:
        raise ValueError("MIDI exceeds the review size limit")
    score = read_gp_guitar_attacks(gp, track_name)
    song = mido.MidiFile(midi)
    if song.type == 2 or song.ticks_per_beat <= 0:
        raise ValueError("Expected synchronous beat-based MIDI")
    if midi_track is None:
        matches = [i for i, track in enumerate(song.tracks) if track.name == track_name]
        if len(matches) != 1:
            raise ValueError("Choose an explicit MIDI track index")
        midi_track = matches[0]
    if not 0 <= midi_track < len(song.tracks):
        raise ValueError("MIDI track index is out of range")
    changes = {0: 500000}
    tick = 0
    for message in mido.merge_tracks(song.tracks):
        tick += message.time
        if message.type == "set_tempo":
            changes[tick] = message.tempo
    ticks = list(changes)
    seconds = [0.0]
    for previous, current in zip(ticks, ticks[1:]):
        seconds.append(
            seconds[-1]
            + mido.tick2second(
                current - previous, song.ticks_per_beat, changes[previous]
            )
        )

    def time_at(tick: float) -> float:
        i = bisect_right(ticks, tick) - 1
        return seconds[i] + mido.tick2second(
            tick - ticks[i], song.ticks_per_beat, changes[ticks[i]]
        )

    score_times = [time_at(float(n.quarter * song.ticks_per_beat)) for n in score]
    by_pitch: dict[int, list[int]] = defaultdict(list)
    for i, n in enumerate(score):
        by_pitch[n.written_midi].append(i)
    times_by_pitch = {
        p: [score_times[i] for i in indices] for p, indices in by_pitch.items()
    }
    tick = 0
    attacks: list[dict[str, int | float]] = []
    edges: list[tuple[float, int, int]] = []
    ambiguous = set()
    for message in song.tracks[midi_track]:
        tick += message.time
        if message.type != "note_on" or not message.velocity:
            continue
        t = time_at(tick)
        index = len(attacks)
        attacks.append(dict(t=round(t, 6), midi=message.note, channel=message.channel))
        times = times_by_pitch.get(message.note, [])
        left = bisect_left(times, t - tolerance_sec)
        right = bisect_right(times, t + tolerance_sec)
        options = by_pitch[message.note][left:right]
        if len({(score[i].dead, score[i].palm_mute) for i in options}) > 1:
            ambiguous.add(index)
            continue
        edges.extend((abs(t - score_times[i]), index, i) for i in options)

    assigned: dict[int, int] = {}
    used: set[int] = set()
    for _, attack, candidate in sorted(edges):
        if attack not in assigned and candidate not in used:
            assigned[attack] = candidate
            used.add(candidate)
    events: dict[str, list[dict]] = {
        "pitched": [],
        "muted": [],
        "ambiguous": [],
        "unmatched_midi": [],
    }
    for i, attack_row in enumerate(attacks):
        if i not in assigned:
            events["ambiguous" if i in ambiguous else "unmatched_midi"].append(
                attack_row
            )
            continue
        candidate = assigned[i]
        note = score[candidate]
        event = asdict(note)
        event["quarter"] = str(note.quarter)
        event["score_t"] = round(score_times[candidate], 6)
        event.update(attack_row)
        if note.dead:
            event["midi_placeholder"] = event.pop("midi")
        events["muted" if note.dead else "pitched"].append(event)
    return dict(
        gp_track=track_name,
        midi_track=midi_track,
        tolerance_sec=tolerance_sec,
        gp_attack_count=len(score),
        midi_attack_count=len(attacks),
        matched_attacks=len(assigned),
        unmatched_gp_count=len(score) - len(used),
        **events,
    )
