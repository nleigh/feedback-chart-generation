"""Versioned musical identities shared by Studio import and publication."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any
from zipfile import ZipFile


Row = dict[str, Any]


@dataclass(frozen=True)
class RecordingClock:
    """Map local chart seconds onto an identified recording's integer timeline."""

    recording_id: str
    sample_rate: int | None
    origin: int = 0

    def __post_init__(self) -> None:
        if len(self.recording_id) != 64 or any(
            c not in "0123456789abcdef" for c in self.recording_id
        ):
            raise ValueError("Invalid recording digest")
        if (
            isinstance(self.origin, bool)
            or not isinstance(self.origin, int)
            or self.origin < 0
        ):
            raise ValueError("Invalid excerpt origin")
        if self.sample_rate is not None and (
            isinstance(self.sample_rate, bool)
            or not isinstance(self.sample_rate, int)
            or self.sample_rate <= 0
        ):
            raise ValueError("Invalid sample rate")

    def position(self, seconds: float) -> int:
        """Return a source frame, or microseconds when no audio rate is known."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid chart time")
        return self.origin + round(seconds * (self.sample_rate or 1_000_000))


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def recording_digest(stems: dict[str, str]) -> str:
    """Identify a recording independently of paths and stem enumeration order."""
    if not stems:
        raise ValueError("Cannot identify a recording without audio")
    return (
        stems["full"] if "full" in stems else _digest(["stems", sorted(stems.items())])
    )


def recording_clock(archive: ZipFile, manifest: Row) -> RecordingClock:
    """Identify exact mix bytes, using a labelled stem set when the mix is absent."""
    import soundfile as sf

    stems = manifest.get("stems") or []
    full = [s for s in stems if s.get("id") == "full"]
    if len(full) > 1:
        raise ValueError("Ambiguous recording identity")
    members = full or stems
    rate = None
    hashes: dict[str, str] = {}
    for stem in members:
        name = stem["file"]
        if stem["id"] in hashes or archive.namelist().count(name) != 1:
            raise ValueError("Ambiguous recording member")
        with archive.open(name) as stream:
            hasher = hashlib.sha256()
            while block := stream.read(1024 * 1024):
                hasher.update(block)
            digest = hasher.hexdigest()
        hashes[stem["id"]] = digest
        if full:
            try:
                with archive.open(name) as stream, sf.SoundFile(stream) as audio:
                    rate = audio.samplerate
            except sf.SoundFileError:
                rate = None
    return RecordingClock(recording_digest(hashes), rate)


def _phrases(clock: RecordingClock, part: str, sections: list[Row]) -> list[Row]:
    result = []
    occurrences: dict[int, int] = {}
    for section in sections:
        if not isinstance(section, dict) or not ("time" in section or "t" in section):
            raise ValueError("Invalid section in Studio chart")
        start = clock.position(_number(section, "time", "t"))
        index = occurrences.get(start, 0)
        occurrences[start] = index + 1
        result.append(
            dict(
                phrase_id=_digest(["phrase", clock.recording_id, part, start, index]),
                start=start,
                name=section.get("name"),
                number=section.get("number"),
            )
        )
    return result


def _number(row: Row, *keys: str, default: float = 0) -> float:
    value = next((row[k] for k in keys if k in row), default)
    if isinstance(value, bool) or not isinstance(value, (float, int, str)):
        raise ValueError(f"Invalid note field {keys[0]}")
    return float(value)


def _wire_digest(wire: Row) -> str:
    return _digest(
        {k: v for k, v in wire.items() if k not in {"t", "time", "id"}}
        | {"t": _number(wire, "t", "time")}
    )


def _content(clock: RecordingClock, note: Row, wire: Row) -> Row:
    start = _number(wire, "t", "time", default=note["t"])
    duration = _number(wire, "d", "sus", "dur", default=note["d"])
    if duration < 0:
        raise ValueError("Negative event duration")
    expression = {
        k: note[k]
        for k in ("techniques", "slide_to_fret", "bend_value", "bend_points", "layer")
        if k in note
    }
    return dict(
        start=clock.position(start),
        end=clock.position(start + duration),
        pitch=note["midi"],
        string=note.get("string"),
        fret=note.get("fret"),
        expression=expression,
        uncertainty=wire.get("uncertainty"),
        source=wire.get("source"),
        wire_sha256=_wire_digest(wire),
    )


def revision(
    clock: RecordingClock,
    part: str,
    role: str,
    open_midi: list[int],
    capo: int,
    sections: list[Row],
    notes: list[Row],
    wire: list[Row],
    *,
    prior: Row | None = None,
    parent_artifact: str | None = None,
    parents: dict[str, list[str]] | None = None,
    saved: Row | None = None,
) -> Row:
    """Migrate legacy events or validate and advance an existing arrangement.

    Parent keys refer to the immediate prior draft's editor IDs. Only explicit
    relationships create split or join edges. Never match by nearest pitch.
    """
    if saved is not None and (
        not isinstance(saved, dict)
        or saved.get("schema_version") != 1
        or prior is not None
    ):
        raise ValueError("Unsupported musical identity schema")
    if prior is not None and (
        not _is_id(parent_artifact)
        or prior.get("revision_id")
        != _digest({k: v for k, v in prior.items() if k != "revision_id"})
    ):
        raise ValueError("Invalid parent revision")
    if prior and prior["clock"] != asdict(clock):
        raise ValueError("Recording clock changed")
    if (prior is None) != (parent_artifact is None):
        raise ValueError("A revision requires both parent identities")
    if saved is not None:
        _validate_links(saved)
    old = prior["events"] if prior else {}
    parents = parents or {}
    events: dict[str, Row] = {}
    archived = (saved or {}).get("events", {})
    if not isinstance(archived, dict):
        raise ValueError("Invalid saved events")
    losses = []
    ordered = sorted(
        wire,
        key=lambda n: (
            _number(n, "t", "time"),
            int(_number(n, "string", "s")),
            int(_number(n, "fret", "f")),
        ),
    )
    for note, raw in zip(notes, ordered, strict=True):
        key = note["id"]
        if not key or key in events or (raw.get("id") and str(raw["id"]) != key):
            raise ValueError("Ambiguous musical event identity")
        content = _content(clock, note, raw)
        if saved is not None:
            entry = archived.get(key)
            if not isinstance(entry, dict):
                raise ValueError("Missing musical event identity")
            event_id = entry.get("event_id")
            ancestors = entry.get("parent_ids")
        elif key in old and key not in parents:
            event_id = old[key]["event_id"]
            ancestors = old[key]["parent_ids"]
        else:
            sources = parents.get(key, [])
            if key in parents and (
                not sources
                or len(set(sources)) != len(sources)
                or any(k not in old for k in sources)
                or (key in old and key not in sources)
            ):
                raise ValueError("Invalid musical event parents")
            ancestors = sorted(old[k]["event_id"] for k in sources)
            event_id = _digest(
                [
                    "event",
                    clock.recording_id,
                    part,
                    key if prior or raw.get("id") else None,
                    content["start"],
                    content["pitch"],
                    content["string"],
                    prior and prior["revision_id"],
                    ancestors,
                ]
            )
        if (
            not _is_id(event_id)
            or not isinstance(ancestors, list)
            or not all(_is_id(item) for item in ancestors)
            or len(set(ancestors)) != len(ancestors)
            or event_id in ancestors
        ):
            raise ValueError("Invalid musical event identity")
        events[key] = dict(event_id=event_id, parent_ids=ancestors, **content)
        if key in old:
            removed = [
                k
                for k in ("source", "uncertainty")
                if old[key][k] is not None and content[k] is None
            ]
            if removed:
                losses.append(dict(event_id=event_id, fields=removed))
    if parents.keys() - events.keys():
        raise ValueError("Missing child event")
    live = {event["event_id"] for event in events.values()}
    if len(live) != len(events):
        raise ValueError("Duplicate musical identity")
    deleted = sorted(
        event["event_id"]
        for event in old.values()
        if event["event_id"] not in live and prior and prior["part"] == part
    )
    document: Row = dict(
        schema_version=1,
        clock=asdict(clock),
        part=part,
        role=role,
        open_midi=open_midi,
        capo=capo,
        phrases=_phrases(clock, part, sections),
        events=events,
        deleted_event_ids=deleted,
        parent_revision_id=prior and prior["revision_id"],
        parent_artifact_id=parent_artifact,
        losses=losses,
    )
    if saved is not None:
        for field in (
            "deleted_event_ids",
            "parent_revision_id",
            "parent_artifact_id",
            "losses",
        ):
            document[field] = saved.get(field)
    document["revision_id"] = _digest(document)
    if saved is not None and document != saved:
        raise ValueError("Musical identity does not match this arrangement")
    if live.intersection(document["deleted_event_ids"]):
        raise ValueError("Deleted identity still active")
    return document


def _is_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _validate_links(document: Row) -> None:
    deleted = document.get("deleted_event_ids")
    if not (
        _is_id(document.get("parent_revision_id"))
        and _is_id(document.get("parent_artifact_id"))
        and isinstance(deleted, list)
        and all(_is_id(item) for item in deleted)
        and len(set(deleted)) == len(deleted)
        and isinstance(document.get("losses"), list)
    ):
        raise ValueError("Invalid musical revision links")
