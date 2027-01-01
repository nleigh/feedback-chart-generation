"""Validate standard MusicXML events and compare them with the source part."""

from __future__ import annotations

from collections import defaultdict, deque
import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import xml.etree.ElementTree as ET

from src.models.note_events import (
    note_dur,
    note_fret,
    note_pitch,
    note_string,
    note_time,
)
from src.models.technique_flags import expanded_techniques


@dataclass
class _Event:
    pitch: int
    start: int
    end: int
    effects: set[str]
    ties: int = 0
    slide_to: int | None = None


def _read_part(score: ET.Element) -> dict[tuple[int, int], deque[_Event]]:
    events: dict[tuple[int, int], deque[_Event]] = defaultdict(deque)
    active: dict[tuple[int, int], deque[_Event]] = defaultdict(deque)
    slides: dict[tuple[int, str], _Event] = {}
    cursor = onset = 0
    if score.findtext("./part/measure/attributes/divisions") != "4":
        raise ValueError("Unexpected MusicXML divisions")
    strings = int(
        score.findtext("./part/measure/attributes/staff-details/staff-lines", "0")
    )
    if strings not in (4, 6):
        raise ValueError("Unexpected MusicXML staff size")
    for item in score.iterfind("./part/measure/note"):
        duration = int(item.findtext("duration", "0"))
        if duration < 1:
            raise ValueError("Invalid MusicXML duration")
        if item.find("chord") is None:
            onset = cursor
            cursor += duration
        if item.find("rest") is not None:
            continue
        string = strings - int(item.findtext("notations/technical/string", "0"))
        fret = int(item.findtext("notations/technical/fret", "-1"))
        key = string, fret
        step = item.findtext("pitch/step", "?")
        pitch = (
            12 * (1 + int(item.findtext("pitch/octave", "-2")))
            + "C D EF G A B".index(step)
            + int(item.findtext("pitch/alter", "0"))
        )
        ties = {tag.get("type") for tag in item.findall("tie")}
        if ties != {tag.get("type") for tag in item.findall("notations/tied")}:
            raise ValueError("MusicXML tie notation disagrees with playback")
        if "stop" in ties:
            if not active[key]:
                raise ValueError("Orphan MusicXML tie")
            event = active[key].popleft()
            if event.end != onset or event.pitch != pitch:
                raise ValueError("Discontinuous MusicXML tie")
            event.end += duration
            event.ties += 1
        else:
            effects = {
                name
                for name, tag in (
                    ("bend", "technical/bend"),
                    ("hammer_on", "technical/hammer-on"),
                    ("pull_off", "technical/pull-off"),
                )
                if item.find(f"notations/{tag}") is not None
            }
            event = _Event(pitch, onset, onset + duration, effects)
            events[key].append(event)
            for slide in item.findall("notations/slide"):
                link = (string, slide.get("number", "1"))
                if slide.get("type") == "stop" and link in slides:
                    source = slides.pop(link)
                    source.slide_to = fret
                    source.effects.add("slide")
                elif slide.get("type") == "start" and link not in slides:
                    slides[link] = event
                else:
                    raise ValueError("Broken MusicXML slide")
        if "start" in ties:
            active[key].append(event)
    if any(active.values()):
        raise ValueError("Unclosed MusicXML tie")
    if slides:
        raise ValueError("Unclosed MusicXML slide")
    return events


def publish_musicxml(
    path: Path,
    document: str,
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    """Read staged notation without private times before replacing an export."""
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        staged.write_bytes(document.encode("utf-8"))
        report = inspect_musicxml(staged.read_bytes(), notes, open_midi)
        staged.replace(path)
        return report


def inspect_musicxml(
    document: str | bytes,
    notes: list[dict[str, Any]],
    open_midi: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    """Compare standard playback events with the expanded arrangement in memory."""
    payload = document.encode("utf-8") if isinstance(document, str) else document
    score = ET.fromstring(payload)
    events = _read_part(score)
    tempo = score.find("./part/measure/direction/sound")
    bpm = float(tempo.attrib["tempo"]) if tempo is not None else 120.0
    changes = []
    ties = 0
    ordered = sorted(notes, key=lambda n: (note_time(n), note_string(n), note_fret(n)))
    for index, note in enumerate(ordered, 1):
        string, fret = note_string(note), note_fret(note)
        if not events[string, fret]:
            raise ValueError(f"MusicXML lost attack or fingering at event {index}")
        event = events[string, fret].popleft()
        if event.pitch != note_pitch(note, open_midi):
            raise ValueError(f"MusicXML changed pitch at event {index}")
        if event.slide_to is not None and event.slide_to != note.get(
            "slide_to_fret", note.get("sl")
        ):
            raise ValueError(f"MusicXML changed slide target at event {index}")
        ties += event.ties
        onset = note_time(note)
        release = onset + note_dur(note)
        attack_ms = round((event.start * 15 / bpm - onset) * 1000, 6)
        release_ms = round((event.end * 15 / bpm - release) * 1000, 6)
        omitted = sorted(set(expanded_techniques(note)) - event.effects)
        if "bend" in event.effects and (note.get("bend_points") or note.get("bnv")):
            omitted.append("bend_curve")
        if attack_ms or release_ms or omitted:
            changes.append(
                dict(
                    event=index,
                    string=string,
                    fret=fret,
                    attack_s=onset,
                    release_s=release,
                    attack_shift_ms=attack_ms,
                    release_shift_ms=release_ms,
                    ties=event.ties,
                    omitted=omitted,
                )
            )
    if any(events.values()):
        raise ValueError("MusicXML contains unexpected attacks or split ties")
    part = dict(
        track=1,
        name="Bass" if len(open_midi) == 4 else "Lead",
        source_events=len(notes),
        tie_segments=ties,
        changes=changes,
    )
    report = dict(
        musicxml_sha256=hashlib.sha256(payload).hexdigest(),
        musicxml_bpm=bpm,
        grid_denominator=16,
        parts=[part],
    )
    return {"interchange": report}
