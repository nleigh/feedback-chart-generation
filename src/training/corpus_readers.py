"""Read local tablature sources into loss-checked guitar notes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from src.training.corpus_schema import CorpusNote


@dataclass
class ReferenceTab:
    """A complete guitar part and its source identity."""

    tuning: list[int]
    lead: list[CorpusNote]
    rhythm: list[CorpusNote] = field(default_factory=list)
    artist: str = ""
    title: str = ""
    capo: int = 0
    technique_supervision: bool = True


def _note(raw: dict[str, Any], tuning: list[int]) -> CorpusNote:
    string = int(raw["string"])
    fret = int(raw["fret"])
    if not 0 <= string < 6:
        raise ValueError("Expected low-to-high string index 0–5")
    return CorpusNote.model_validate(
        {
            "start": raw.get("start", raw.get("t", raw.get("time"))),
            "duration": raw.get("duration", raw.get("d", raw.get("sus"))),
            "pitch": raw.get(
                "pitch", raw.get("midi", raw.get("midi_pitch", tuning[string] + fret))
            ),
            "string": string,
            "fret": fret,
            "techniques": raw.get("techniques", []),
            **(
                {"verified_techniques": raw["verified_techniques"]}
                if "verified_techniques" in raw
                else {}
            ),
            "bend_points": raw.get("bend_points", []),
        }
    )


def _seconds(clock: float, tempos: dict[float, float]) -> float:
    current = 0.0
    seconds = 0.0
    bpm = 120.0
    for position, value in sorted(tempos.items()):
        if position > clock:
            break
        if value <= 0:
            raise ValueError("Tempo must be positive")
        seconds += (position - current) * 60 / bpm
        current, bpm = position, value
    return seconds + (clock - current) * 60 / bpm


def read_musicxml(path: Path, tuning: list[int]) -> ReferenceTab:
    """Read a score-partwise guitar tab with divisions, voices, tempo and ties."""
    payload = path.read_bytes()
    if b"<!ENTITY" in payload.upper():
        raise ValueError("XML entities are unsupported")
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise ValueError(f"Malformed MusicXML: {exc}") from exc
    for el in root.iter():
        el.tag = el.tag.rsplit("}", 1)[-1]
    if root.tag != "score-partwise":
        raise ValueError("Expected score-partwise MusicXML")
    parts = [
        part
        for part in root.findall("part")
        if part.find(".//technical/string") is not None
    ]
    if len(parts) != 1:
        raise ValueError("MusicXML must contain one explicit guitar tablature part")
    part = parts[0]
    staff_tuning = part.findall(".//staff-details/staff-tuning")
    capo = int(part.findtext(".//staff-details/capo", "0"))
    tuning = list(tuning)
    steps = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
    if staff_tuning:
        entries = {
            int(el.attrib["line"]): 12 * (int(el.findtext("tuning-octave", "0")) + 1)
            + steps[el.findtext("tuning-step", "")]
            + int(el.findtext("tuning-alter", "0"))
            for el in staff_tuning
        }
        if set(entries) != set(range(1, 7)):
            raise ValueError("Expected six MusicXML staff tuning lines")
        tuning = [entries[n] for n in range(1, 7)]
    tuning = [value + capo for value in tuning]
    tempos: dict[float, float] = {}
    events: list[tuple[float, float, ET.Element]] = []
    base = 0.0
    divisions = 1
    for measure in part.findall("measure"):
        cursor, furthest, attack = base, base, base
        if measure.find(".//repeat") is not None:
            raise ValueError("Expand MusicXML repeats before corpus import")
        for el in measure:
            if el.tag == "attributes":
                divisions = int(el.findtext("divisions", str(divisions)))
                if divisions <= 0:
                    raise ValueError("MusicXML divisions must be positive")
            elif el.tag in {"backup", "forward"}:
                duration = float(el.findtext("duration", "0")) / divisions
                cursor += duration if el.tag == "forward" else -duration
            elif el.tag in {"direction", "sound"}:
                sound = el if el.tag == "sound" else el.find("sound")
                if sound is not None and "tempo" in sound.attrib:
                    offset = float(el.findtext("offset", "0")) / divisions
                    tempos[cursor + offset] = float(sound.attrib["tempo"])
            elif el.tag == "note" and el.find("grace") is None:
                duration = float(el.findtext("duration", "0")) / divisions
                if el.find("chord") is None:
                    attack = cursor
                    cursor += duration
                if el.find("rest") is None:
                    events.append((attack, duration, el))
            furthest = max(furthest, cursor)
        base = furthest
    notes: list[CorpusNote] = []
    ties: dict[tuple[int, int], CorpusNote] = {}
    for position, length, el in sorted(events, key=lambda item: item[0]):
        string = el.findtext(".//technical/string")
        fret = el.findtext(".//technical/fret")
        if string is None or fret is None:
            raise ValueError("Pitched MusicXML note is missing string/fret")
        coords = dict(
            piece.split("=", 1)
            for piece in el.findtext(".//technical/other-technical", "").split(";")
            if "=" in piece
        )
        start = float(
            el.get("timestamp", coords.get("t", str(_seconds(position, tempos))))
        )
        end = _seconds(position + length, tempos)
        duration = float(
            el.get(
                "durationSec", coords.get("d", str(end - _seconds(position, tempos)))
            )
        )
        techniques = [
            flag
            for flag, query in (
                ("hammer_on", ".//technical/hammer-on"),
                ("pull_off", ".//technical/pull-off"),
                ("slide", ".//slide"),
                ("bend", ".//technical/bend"),
            )
            if el.find(query) is not None
        ]
        bend_points = []
        bend = el.find(".//technical/bend")
        if bend is not None and (alter := bend.findtext("bend-alter")) is not None:
            amount = float(alter)
            start_value = amount if bend.find("pre-bend") is not None else 0.0
            end_value = 0.0 if bend.find("release") is not None else amount
            bend_points = [
                {"t": start, "v": start_value},
                {"t": start + duration, "v": end_value},
            ]
            if start_value == end_value == 0:
                bend_points.insert(1, {"t": start + duration * 0.5, "v": amount})
        note = _note(
            {
                "t": start,
                "d": duration,
                "string": 6 - int(string),
                "fret": int(fret),
                "techniques": techniques,
                "bend_points": bend_points,
            },
            tuning,
        )
        slot = (note.string, note.fret)
        flags = {tie.get("type") for tie in el.findall("tie")}
        if "stop" in flags:
            previous = ties.pop(slot, None)
            if previous is None:
                raise ValueError("MusicXML tie has no matching attack")
            previous.duration = note.start + note.duration - previous.start
            previous.techniques = list(
                dict.fromkeys(previous.techniques + note.techniques)
            )
            previous.bend_points = list(
                {
                    point["t"]: point
                    for point in previous.bend_points + note.bend_points
                }.values()
            )
            note = previous
        else:
            notes.append(note)
        if "start" in flags:
            ties[slot] = note
    if ties:
        raise ValueError("MusicXML tie has no ending")
    artist = next(
        (
            el.text or ""
            for el in root.findall("./identification/creator")
            if el.get("type") in {"artist", "composer"}
        ),
        "",
    )
    return ReferenceTab(
        tuning,
        notes,
        artist=artist,
        title=root.findtext("work/work-title", ""),
        capo=capo,
    )


def read_gp5(path: Path) -> ReferenceTab:
    """Read a six-string GP5 guitar part using its beat timing and tuning."""
    import importlib

    gp = importlib.import_module("guitarpro")
    try:
        song = gp.parse(str(path))
    except (gp.models.GPException, EOFError) as exc:
        raise ValueError(f"Malformed GP5: {exc}") from exc
    tracks = [
        track
        for track in song.tracks
        if not track.isPercussionTrack and len(track.strings) == 6
    ]
    if len(tracks) != 1:
        raise ValueError("GP5 corpus input requires one six-string guitar track")
    track = tracks[0]
    tuning = [int(s.value) + int(track.offset) for s in reversed(track.strings)]
    quarter = gp.models.Duration.quarterTime
    tempos = {0.0: float(song.tempo)}
    beats: dict[float, list[Any]] = {}
    for item in song.tracks:
        for measure in item.measures:
            if (
                measure.isRepeatOpen
                or measure.repeatClose > 0
                or measure.header.repeatAlternative
            ):
                raise ValueError("Expand GP5 repeats before corpus import")
            for voice in measure.voices:
                for beat in voice.beats:
                    if beat.start is None:
                        continue
                    position = (beat.start - quarter) / quarter
                    mix = beat.effect.mixTableChange
                    if mix is not None and mix.tempo is not None:
                        tempos[position] = float(mix.tempo.value)
                    if item is track:
                        beats.setdefault(position, []).append(beat)
    notes: list[CorpusNote] = []
    preceding: dict[int, CorpusNote] = {}
    for position, siblings in sorted(beats.items()):
        start = _seconds(position, tempos)
        for beat in siblings:
            end = _seconds(position + beat.duration.time / quarter, tempos)
            for value in beat.notes:
                string = 6 - int(value.string)
                if value.type.name == "tie":
                    if string not in preceding:
                        raise ValueError("GP5 tie has no matching attack")
                    previous = preceding[string]
                    previous.duration = end - previous.start
                elif value.type.name == "normal":
                    effect = value.effect
                    techniques = [
                        name
                        for name, enabled in (
                            ("slide", effect.slides),
                            ("bend", effect.isBend),
                            ("vibrato", effect.vibrato),
                            ("palm_mute", effect.palmMute),
                        )
                        if enabled
                    ]
                    bend_points = [
                        {
                            "t": start
                            + (end - start)
                            * p.position
                            / gp.models.BendEffect.maxPosition,
                            "v": p.value / gp.models.BendEffect.semitoneLength,
                        }
                        for p in (effect.bend.points if effect.bend else [])
                    ]
                    note = _note(
                        {
                            "t": start,
                            "d": end - start,
                            "string": string,
                            "fret": value.value,
                            "techniques": techniques,
                            "bend_points": bend_points,
                        },
                        tuning,
                    )
                    notes.append(note)
                    preceding[string] = note
    return ReferenceTab(
        tuning, notes, artist=song.artist, title=song.title, capo=track.offset
    )


def read_local_tab(path: Path, tuning: list[int]) -> ReferenceTab:
    """Load one supported local annotation format without aligning it to audio."""
    if path.suffix.lower() in {".musicxml", ".xml"}:
        return read_musicxml(path, tuning)
    if path.suffix.lower() == ".gp5":
        return read_gp5(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if path.suffix.lower() == ".jams":
        notes = []
        for annotation in data["annotations"]:
            namespace = annotation.get("namespace")
            if namespace not in {"tab_note", "note_midi"}:
                continue
            for row in annotation["data"]:
                value = row["value"]
                if namespace == "tab_note":
                    note = {**value, "string": 6 - int(value["string"])}
                else:
                    string = int(annotation["annotation_metadata"]["data_source"])
                    note = {
                        "string": string,
                        "fret": round(float(value)) - tuning[string],
                    }
                notes.append(
                    _note(
                        {**note, "start": row["time"], "duration": row["duration"]},
                        tuning,
                    )
                )
        metadata = data.get("file_metadata", {})
        return ReferenceTab(
            tuning,
            notes,
            artist=metadata.get("artist", ""),
            title=metadata.get("title", ""),
        )
    from src.training.open_technique_corpora import requires_technique_mask
    from src.training.corpus_schema import validate_source_groups

    validate_source_groups([{**data, "split": "train"}])
    if requires_technique_mask(data):
        global_classes = data.get("verified_techniques", [])
        if not isinstance(global_classes, list) or not all(
            isinstance(c, str) for c in global_classes
        ):
            raise ValueError("Invalid verified technique classes")
        for item in data["lead_notes"]:
            verified = item.setdefault("verified_techniques", global_classes)
            if (
                not isinstance(verified, list)
                or not all(isinstance(c, str) for c in verified)
                or (
                    "verified_techniques" in data
                    and not set(verified) <= set(global_classes)
                )
            ):
                raise ValueError("Note exceeds verified technique classes")
    effective = list(data.get("effective_open_midi", tuning))
    return ReferenceTab(
        effective,
        [_note(n, effective) for n in data["lead_notes"]],
        [_note(n, effective) for n in data.get("rhythm_only_notes", [])],
        artist=data.get("artist", ""),
        title=data.get("title", ""),
        capo=int(data.get("capo", 0)),
        technique_supervision=data.get("technique_supervision", True) is True,
    )
