"""Shared publication and inspection contract for supported music packages."""

from __future__ import annotations

import json
import math
from pathlib import PurePosixPath
from typing import Any
from zipfile import ZipFile

import yaml

from src.models.chart import CanonicalNote, STANDARD_E_TUNING
from src.models.chord_events import flatten_chord_notes
from src.models.feedpak_manifest import FeedPakManifest
from src.models.playability import validate_string_intervals

PACKAGE_VALIDATION_VERSION = "package-validation-v1"
MAX_MEMBERS = 256
MAX_MEMBER_BYTES = 512 * 1024 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
MAX_DOCUMENT_BYTES = 64 * 1024 * 1024
MAX_COVER_BYTES = 16 * 1024 * 1024
MAX_COVER_DIMENSION = 8192
MAX_DURATION = 3600.0


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in result:
            raise ValueError(f"Duplicate or non-string document key: {key}")
        result[key] = value
    return result


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node: Any, deep: bool = False) -> dict[str, Any]:
        """Construct a mapping while rejecting ambiguous document keys."""
        return _pairs(
            [
                (
                    self.construct_object(k, deep=deep),
                    self.construct_object(v, deep=deep),
                )
                for k, v in node.value
            ]
        )


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant is not allowed: {token}")


def _document(archive: ZipFile, name: str) -> dict[str, Any]:
    if archive.getinfo(name).file_size > MAX_DOCUMENT_BYTES:
        raise ValueError(f"Document exceeds size limit: {name}")
    with archive.open(name) as stream:
        data = stream.read(MAX_DOCUMENT_BYTES + 1)
    if len(data) > MAX_DOCUMENT_BYTES:
        raise ValueError(f"Document exceeds size limit: {name}")
    if name.endswith(".yaml"):
        depth = 0
        for event in yaml.parse(data):
            if isinstance(event, yaml.AliasEvent):
                raise ValueError("YAML aliases are not supported")
            if isinstance(event, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
                depth += 1
                if depth > 32:
                    raise ValueError("Document nesting exceeds limit")
            elif isinstance(event, (yaml.MappingEndEvent, yaml.SequenceEndEvent)):
                depth -= 1
        result = yaml.load(data, Loader=_Loader)
    else:
        result = json.loads(
            data, object_pairs_hook=_pairs, parse_constant=_reject_nonfinite
        )
    if not isinstance(result, dict):
        raise ValueError(f"Document must be an object: {name}")
    return result


def _json_list_document(archive: ZipFile, name: str) -> list[Any]:
    if archive.getinfo(name).file_size > MAX_DOCUMENT_BYTES:
        raise ValueError(f"Document exceeds size limit: {name}")
    with archive.open(name) as stream:
        data = stream.read(MAX_DOCUMENT_BYTES + 1)
    if len(data) > MAX_DOCUMENT_BYTES:
        raise ValueError(f"Document exceeds size limit: {name}")
    result = json.loads(
        data, object_pairs_hook=_pairs, parse_constant=_reject_nonfinite
    )
    if not isinstance(result, list):
        raise ValueError(f"Document must be a list: {name}")
    return result


def _path(name: Any) -> str:
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or ":" in name
        or "\x00" in name
        or name.startswith("/")
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise ValueError(f"Non-canonical package member path: {name!r}")
    return name


def _number(value: Any, label: str, maximum: float = MAX_DURATION) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= maximum:
        raise ValueError(f"{label} is outside the supported range")
    return number


def _chart(archive: ZipFile, entry: dict[str, Any], duration: float) -> None:
    chart = _document(archive, entry["file"])
    kind = entry.get("type", "lead")
    if kind not in {"lead", "rhythm", "piano", "vocals"}:
        raise ValueError(f"Unsupported arrangement type: {kind}")
    for key in ("tuning", "capo"):
        if key in chart and json.dumps(chart[key], allow_nan=False) != json.dumps(
            entry.get(key), allow_nan=False
        ):
            raise ValueError(f"Arrangement {key} disagrees with manifest")
    events = chart.get("lyrics" if kind == "vocals" else "notes")
    if not isinstance(events, list):
        raise ValueError("Arrangement requires an event list")
    if kind in {"lead", "rhythm"}:
        events = flatten_chord_notes(chart)
        tuning = entry.get("tuning")
        capo = entry.get("capo")
        if (
            not isinstance(tuning, list)
            or len(tuning) != 6
            or any(
                (not isinstance(offset, int) or isinstance(offset, bool))
                or not -24 <= offset <= 24
                for offset in tuning
            )
            or (not isinstance(capo, int) or isinstance(capo, bool))
            or not 0 <= capo <= 24
        ):
            raise ValueError(
                "Guitar package requires explicit six-string tuning and capo"
            )
        for event in events:
            note = CanonicalNote.model_validate(event)
            if note.t + note.d > duration + 0.001:
                raise ValueError("Note exceeds song duration")
            pitch = (
                STANDARD_E_TUNING[note.string] + tuning[note.string] + capo + note.fret
            )
            if not 0 <= pitch <= 127 or (
                note.expectedMidi is not None and note.expectedMidi != pitch
            ):
                raise ValueError("Note pitch disagrees with tuning/capo/fret")
        validate_string_intervals(events)
        raw_levels = chart.get("levels")
        if raw_levels is not None:
            if not isinstance(raw_levels, list):
                raise ValueError("Arrangement levels must be a list")
            for level in raw_levels:
                if not isinstance(level, dict) or not isinstance(
                    level.get("notes"), list
                ):
                    raise ValueError("Each DD level must contain a notes list")
                lvl_events = flatten_chord_notes(level)
                for event in lvl_events:
                    note = CanonicalNote.model_validate(event)
                    if note.t + note.d > duration + 0.001:
                        raise ValueError("DD level note exceeds song duration")
                    pitch = (
                        STANDARD_E_TUNING[note.string]
                        + tuning[note.string]
                        + capo
                        + note.fret
                    )
                    if not 0 <= pitch <= 127 or (
                        note.expectedMidi is not None and note.expectedMidi != pitch
                    ):
                        raise ValueError(
                            "DD level note pitch disagrees with tuning/capo/fret"
                        )
                validate_string_intervals(lvl_events)
    else:
        for event in events:
            if not isinstance(event, dict):
                raise ValueError("Arrangement events must be objects")
            start = _number(event.get("time"), "Event time")
            length = _number(
                event.get("length" if kind == "vocals" else "duration"),
                "Event duration",
            )
            if start + length > duration + 0.001:
                raise ValueError("Event exceeds song duration")
            if kind == "piano":
                _number(event.get("pitch"), "Piano pitch", 127)
            elif not isinstance(event.get("lyric"), str):
                raise ValueError("Lyric must be text")


def _audio(archive: ZipFile, name: str, duration: float, preview: bool) -> None:
    import numpy as np
    import soundfile as sf

    formats = {".wav": "WAV", ".ogg": "OGG", ".flac": "FLAC"}
    expected = formats.get(PurePosixPath(name).suffix.lower())
    if expected is None:
        raise ValueError(f"Unsupported audio format: {name}")
    with archive.open(name) as stream, sf.SoundFile(stream) as audio:
        if audio.format != expected or not 1 <= audio.channels <= 8:
            raise ValueError(f"Audio format or channels are invalid: {name}")
        if not 8000 <= audio.samplerate <= 192000 or audio.frames <= 0:
            raise ValueError(f"Audio rate or length is invalid: {name}")
        seconds = audio.frames / audio.samplerate
        if seconds > MAX_DURATION or seconds > duration + 0.1:
            raise ValueError(f"Audio exceeds duration limit: {name}")
        if not preview and abs(seconds - duration) > 0.1:
            raise ValueError(f"Audio duration disagrees with manifest: {name}")
        frames = 0
        for block in audio.blocks(blocksize=8192, dtype="float32"):
            frames += len(block)
            if frames > audio.samplerate * MAX_DURATION or not np.isfinite(block).all():
                raise ValueError(f"Invalid decoded audio: {name}")
        if frames != audio.frames:
            raise ValueError(f"Truncated decoded audio: {name}")


def _cover(archive: ZipFile, name: str) -> None:
    import io
    from PIL import Image

    formats = {
        ".jpg": "JPEG",
        ".jpeg": "JPEG",
        ".png": "PNG",
        ".webp": "WEBP",
    }
    expected = formats.get(PurePosixPath(name).suffix.lower())
    if expected is None:
        raise ValueError(f"Unsupported cover image format: {name}")
    info = archive.getinfo(name)
    if info.file_size <= 0 or info.file_size > MAX_COVER_BYTES:
        raise ValueError(f"Cover image size is invalid: {name}")
    with archive.open(name) as stream:
        raw = stream.read(MAX_COVER_BYTES + 1)
    if not raw or len(raw) > MAX_COVER_BYTES:
        raise ValueError(f"Cover image size is invalid: {name}")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            fmt = img.format
            width, height = img.size
            img.verify()
    except Exception as exc:
        raise ValueError(f"Invalid cover image {name}: {exc}") from exc
    if fmt != expected or not (
        1 <= width <= MAX_COVER_DIMENSION and 1 <= height <= MAX_COVER_DIMENSION
    ):
        raise ValueError(f"Cover image format or dimensions are invalid: {name}")


def _song_timeline(archive: ZipFile, name: str, duration: float) -> None:
    if not name.endswith(".json"):
        raise ValueError(f"song_timeline must be JSON: {name}")
    payload = _document(archive, name)
    beats = payload.get("beats")
    sections = payload.get("sections")
    if not isinstance(beats, list) or not isinstance(sections, list):
        raise ValueError(f"song_timeline requires beats and sections lists: {name}")
    for beat in beats:
        if not isinstance(beat, dict):
            raise ValueError(f"song_timeline beat must be an object: {name}")
        _number(beat.get("time"), "Timeline beat time", duration + 2.0)
        measure = beat.get("measure", -1)
        if isinstance(measure, bool) or not isinstance(measure, int):
            raise ValueError(f"song_timeline beat measure must be an int: {name}")
    for section in sections:
        if not isinstance(section, dict):
            raise ValueError(f"song_timeline section must be an object: {name}")
        sec_time = section.get("time", section.get("start_time"))
        _number(sec_time, "Timeline section time", duration + 2.0)
        if not isinstance(section.get("name"), str) or not section["name"].strip():
            raise ValueError(f"song_timeline section name is required: {name}")
    if "tempos" in payload and payload["tempos"] is not None:
        if not isinstance(payload["tempos"], list):
            raise ValueError(f"song_timeline tempos must be a list: {name}")
        for ev in payload["tempos"]:
            if not isinstance(ev, dict):
                raise ValueError(f"song_timeline tempo entry must be an object: {name}")
            _number(ev.get("time"), "Tempo time", duration + 2.0)
            bpm = _number(ev.get("bpm"), "Tempo BPM", 400.0)
            if bpm <= 0.0:
                raise ValueError(f"song_timeline BPM must be positive: {name}")
    if "time_signatures" in payload and payload["time_signatures"] is not None:
        if not isinstance(payload["time_signatures"], list):
            raise ValueError(f"song_timeline time_signatures must be a list: {name}")
        for ev in payload["time_signatures"]:
            if not isinstance(ev, dict):
                raise ValueError(f"song_timeline ts entry must be an object: {name}")
            _number(ev.get("time"), "Time signature time", duration + 2.0)
            ts = ev.get("ts")
            if (
                not isinstance(ts, list)
                or len(ts) != 2
                or any(
                    isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in ts
                )
            ):
                raise ValueError(f"Invalid song_timeline time signature: {name}")


def _keys(archive: ZipFile, name: str, duration: float) -> None:
    if not name.endswith(".json"):
        raise ValueError(f"keys sidecar must be JSON: {name}")
    payload = _document(archive, name)
    ver = payload.get("version", 1)
    if isinstance(ver, bool) or not isinstance(ver, int):
        raise ValueError(f"keys version must be an int: {name}")
    events = payload.get("events")
    if not isinstance(events, list):
        raise ValueError(f"keys events must be a list: {name}")
    for ev in events:
        if not isinstance(ev, dict):
            raise ValueError(f"keys event must be an object: {name}")
        _number(ev.get("t"), "Key event time", duration + 2.0)
        if not isinstance(ev.get("key"), str) or not ev["key"].strip():
            raise ValueError(f"keys event requires non-empty key: {name}")
        if "scale" in ev and ev["scale"] is not None:
            if not isinstance(ev["scale"], str) or not ev["scale"].strip():
                raise ValueError(f"keys event scale must be a string: {name}")


def _lyrics(archive: ZipFile, name: str, duration: float) -> None:
    if not name.endswith(".json"):
        raise ValueError(f"lyrics sidecar must be JSON: {name}")
    entries = _json_list_document(archive, name)
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError(f"lyrics entry must be an object: {name}")
        start = _number(item.get("t"), "Lyric time", duration + 0.5)
        dur = _number(item.get("d"), "Lyric duration", duration + 0.5)
        if start + dur > duration + 0.5:
            raise ValueError(f"Lyric exceeds song duration: {name}")
        if not isinstance(item.get("w"), str):
            raise ValueError(f"Lyric text must be a string: {name}")


def _vocal_pitch(archive: ZipFile, name: str, duration: float) -> None:
    if not name.endswith(".json"):
        raise ValueError(f"vocal_pitch sidecar must be JSON: {name}")
    payload = _document(archive, name)
    ver = payload.get("version", 1)
    if isinstance(ver, bool) or not isinstance(ver, int):
        raise ValueError(f"vocal_pitch version must be an int: {name}")
    notes = payload.get("notes")
    if not isinstance(notes, list):
        raise ValueError(f"vocal_pitch notes must be a list: {name}")
    for item in notes:
        if not isinstance(item, dict):
            raise ValueError(f"vocal_pitch note must be an object: {name}")
        start = _number(item.get("t"), "Vocal pitch time", duration + 0.5)
        dur = _number(item.get("d"), "Vocal pitch duration", duration + 0.5)
        if start + dur > duration + 0.5:
            raise ValueError(f"Vocal pitch exceeds song duration: {name}")
        midi = item.get("midi")
        if isinstance(midi, bool) or not isinstance(midi, int) or not 0 <= midi <= 127:
            raise ValueError(f"vocal_pitch midi must be int in 0..127: {name}")


def _drum_tab(archive: ZipFile, name: str, duration: float) -> None:
    if not name.endswith(".json"):
        raise ValueError(f"drum_tab sidecar must be JSON: {name}")
    payload = _document(archive, name)
    ver = payload.get("version", 1)
    if isinstance(ver, bool) or not isinstance(ver, int):
        raise ValueError(f"drum_tab version must be an int: {name}")
    kit = payload.get("kit", [])
    if kit is not None and not isinstance(kit, list):
        raise ValueError(f"drum_tab kit must be a list: {name}")
    hits = payload.get("hits")
    if not isinstance(hits, list):
        raise ValueError(f"drum_tab hits must be a list: {name}")
    for hit in hits:
        if not isinstance(hit, dict):
            raise ValueError(f"drum_tab hit must be an object: {name}")
        _number(hit.get("t"), "Drum hit time", duration + 0.5)
        if not isinstance(hit.get("p"), str) or not hit["p"].strip():
            raise ValueError(f"drum_tab hit requires piece id: {name}")


def _notation(archive: ZipFile, name: str, duration: float) -> None:
    if not name.endswith(".json"):
        raise ValueError(f"notation sidecar must be JSON: {name}")
    payload = _document(archive, name)
    ver = payload.get("version", 1)
    if isinstance(ver, bool) or not isinstance(ver, int):
        raise ValueError(f"notation version must be an int: {name}")
    staves = payload.get("staves")
    measures = payload.get("measures")
    if not isinstance(staves, list) or not isinstance(measures, list):
        raise ValueError(f"notation requires staves and measures lists: {name}")
    for measure in measures:
        if not isinstance(measure, dict):
            raise ValueError(f"notation measure must be an object: {name}")
        if "t" in measure:
            _number(measure["t"], "Notation measure time", duration + 2.0)


def _validate_optional_manifest_metadata(manifest: dict[str, Any]) -> None:
    for int_field in ("track", "disc"):
        if int_field in manifest and manifest[int_field] is not None:
            val = manifest[int_field]
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"Manifest {int_field} must be a positive integer")
    if "genres" in manifest and manifest["genres"] is not None:
        genres = manifest["genres"]
        if not isinstance(genres, list) or any(
            not isinstance(g, str) or not g.strip() for g in genres
        ):
            raise ValueError("Manifest genres must be a list of non-empty strings")
    if "authors" in manifest and manifest["authors"] is not None:
        authors = manifest["authors"]
        if not isinstance(authors, list) or any(
            not isinstance(a, dict)
            or not isinstance(a.get("name"), str)
            or not a["name"].strip()
            for a in authors
        ):
            raise ValueError("Manifest authors entries require a non-empty name")
    if "lyrics_source" in manifest and manifest["lyrics_source"] is not None:
        allowed_sources = {
            "authored",
            "transcribed",
            "user",
            "xml",
            "notechart",
            "whisperx",
            "sng",
        }
        if manifest["lyrics_source"] not in allowed_sources:
            raise ValueError(
                f"Unsupported lyrics_source: {manifest['lyrics_source']!r}"
            )


def validate_package(archive: ZipFile) -> None:
    """Reject invalid supported packages before publication or during inspection.

    Raises ValueError or the underlying parser/decoder error on failure. Limits
    bound archive sizes and decoded frames, not native decoder wall-clock time.
    This validates supported representations, not musical transcription quality.
    """
    members = archive.infolist()
    if (
        len(members) > MAX_MEMBERS
        or sum(m.file_size for m in members) > MAX_TOTAL_BYTES
    ):
        raise ValueError("Package exceeds archive limits")
    names: set[str] = set()
    folded: set[str] = set()
    for member in members:
        name = _path(member.filename)
        if name.casefold() in folded:
            raise ValueError(f"Duplicate package member: {name}")
        if (
            member.is_dir()
            or member.file_size > MAX_MEMBER_BYTES
            or member.flag_bits & 1
        ):
            raise ValueError(f"Unsupported or oversized package member: {name}")
        names.add(name)
        folded.add(name.casefold())
    for name in names:
        if any(
            str(parent).casefold() in folded for parent in PurePosixPath(name).parents
        ):
            raise ValueError("Package member is also a parent directory")
    manifests = [name for name in ("manifest.yaml", "manifest.json") if name in names]
    if not manifests:
        raise ValueError("Missing manifest file")
    manifest = _document(archive, manifests[0])
    canonical_manifest = json.dumps(manifest, sort_keys=True, allow_nan=False)
    if (
        len(manifests) == 2
        and json.dumps(
            _document(archive, manifests[1]), sort_keys=True, allow_nan=False
        )
        != canonical_manifest
    ):
        raise ValueError("YAML/JSON manifests disagree")
    if manifest.get("format_version") == "2.0" and "feedpak_version" not in manifest:
        parsed = FeedPakManifest.model_validate(manifest)
        if errors := parsed.publication_errors():
            raise ValueError("; ".join(errors))
    elif not (
        manifest.get("feedpak_version") == "1.2.0" and "format_version" not in manifest
    ):
        raise ValueError("Unsupported or missing package version")
    for field in ("title", "artist"):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise ValueError(f"Manifest {field} is required")
    _validate_optional_manifest_metadata(manifest)
    duration = _number(manifest.get("duration"), "Song duration")
    if duration == 0:
        raise ValueError("Song duration must be positive")
    referenced: set[str] = set(manifests)
    drum_tab_refs: set[str] = set()
    for group in ("arrangements", "stems"):
        entries = manifest.get(group)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Manifest requires {group}")
        ids: set[str] = set()
        display_names: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid {group} entry")
            identity = entry.get("id")
            if (
                not isinstance(identity, str)
                or not identity.strip()
                or identity.casefold() in ids
            ):
                raise ValueError(f"Missing or duplicate {group} ID")
            ids.add(identity.casefold())
            if group == "arrangements":
                display = entry.get("name")
                if (
                    not isinstance(display, str)
                    or not display.strip()
                    or display.casefold() in display_names
                ):
                    raise ValueError("Missing or duplicate arrangement name")
                display_names.add(display.casefold())
                arr_kind = str(entry.get("type", "lead")).strip().lower()
                if arr_kind in {"drums", "drum"}:
                    dt_name = _path(entry.get("drum_tab"))
                    if dt_name not in names:
                        raise ValueError(f"Missing drum_tab member: {dt_name}")
                    if dt_name not in drum_tab_refs:
                        if dt_name in referenced:
                            raise ValueError(f"Multiply referenced member: {dt_name}")
                        referenced.add(dt_name)
                        drum_tab_refs.add(dt_name)
                        _drum_tab(archive, dt_name, duration)
                    continue
                name = _path(entry.get("file"))
                if name not in names or name in referenced:
                    raise ValueError(f"Missing or multiply referenced member: {name}")
                referenced.add(name)
                if not name.endswith(".json"):
                    raise ValueError("Raw XML arrangements are unsupported")
                _chart(archive, entry, duration)
                if "notation" in entry and entry["notation"] is not None:
                    not_name = _path(entry["notation"])
                    if not_name not in names or not_name in referenced:
                        raise ValueError(
                            f"Missing or multiply referenced notation: {not_name}"
                        )
                    referenced.add(not_name)
                    _notation(archive, not_name, duration)
            else:
                name = _path(entry.get("file"))
                if name not in names or name in referenced:
                    raise ValueError(f"Missing or multiply referenced member: {name}")
                referenced.add(name)
                _audio(archive, name, duration, False)
    if "preview" in manifest:
        name = _path(manifest["preview"])
        if name not in names or name in referenced:
            raise ValueError("Missing or multiply referenced preview")
        referenced.add(name)
        _audio(archive, name, duration, True)
    if "cover" in manifest and manifest["cover"] is not None:
        name = _path(manifest["cover"])
        if name not in names or name in referenced:
            raise ValueError("Missing or multiply referenced cover")
        referenced.add(name)
        _cover(archive, name)
    for sidecar_key, validator_fn in (
        ("song_timeline", _song_timeline),
        ("keys", _keys),
        ("lyrics", _lyrics),
        ("vocal_pitch", _vocal_pitch),
    ):
        if sidecar_key in manifest and manifest[sidecar_key] is not None:
            name = _path(manifest[sidecar_key])
            if name not in names or name in referenced:
                raise ValueError(f"Missing or multiply referenced {sidecar_key}")
            referenced.add(name)
            validator_fn(archive, name, duration)
    if "drum_tab" in manifest and manifest["drum_tab"] is not None:
        name = _path(manifest["drum_tab"])
        if name not in names:
            raise ValueError(f"Missing drum_tab member: {name}")
        if name not in drum_tab_refs:
            if name in referenced:
                raise ValueError(f"Multiply referenced drum_tab: {name}")
            referenced.add(name)
            drum_tab_refs.add(name)
            _drum_tab(archive, name, duration)
    if names != referenced:
        raise ValueError(f"Unreferenced package members: {sorted(names - referenced)}")
