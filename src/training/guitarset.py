"""Versioned GuitarSet annotation conversion and conservative corpus partitions."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
import zipfile

from src.models.chart import STANDARD_E_TUNING

CONTRACT_VERSION = "guitarset-recorded-mic-v1"
PARTITION_VERSION = "guitarset-performer-progression-disjoint-v1"
RELEASE_URL = "https://zenodo.org/records/3371780"
ARCHIVES = {
    "annotation": (39132574, "b39b78e63d3446f2e54ddb7a54df9b10"),
    "audio": (656927981, "275966d6610ac34999b58426beb119c3"),
}
KNOWN_ERRORS = {
    "04_BN3-154-E_comp": "https://github.com/marl/GuitarSet/issues/5",
    "04_Jazz1-200-B_comp": "https://github.com/marl/GuitarSet/issues/5",
    "02_Funk2-119-G_comp": "https://github.com/marl/GuitarSet/issues/4",
}
_NAME = re.compile(
    r"(?P<performer>0[0-5])_(?P<family>(?:BN|Funk|Jazz|Rock|SS)(?P<number>[123]))"
    r"-(?P<tempo>[1-9][0-9]{1,2})-(?P<key>[A-G](?:#|b)?)_(?P<style>comp|solo)"
)


def recording_identity(name: str) -> dict[str, Any]:
    """Decode the release's explicit filename convention, rejecting other names."""
    match = _NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"Invalid GuitarSet recording identity: {name}")
    fields = match.groupdict()
    performer_split = (
        "train"
        if fields["performer"] < "04"
        else ("val" if fields["performer"] == "04" else "test")
    )
    family_split = {"1": "train", "2": "val", "3": "test"}[fields["number"]]
    reasons = []
    if name in KNOWN_ERRORS:
        reasons.append("known_annotation_error")
    if performer_split != family_split:
        reasons.append("performer_progression_cross_assignment")
    return {
        "recording_id": name,
        "performer_id": fields["performer"],
        "progression_family": fields["family"],
        "tempo_bpm": int(fields["tempo"]),
        "key": fields["key"],
        "style": fields["style"],
        "split": None if reasons else performer_split,
        "exclusion_reasons": reasons,
        "known_error_url": KNOWN_ERRORS.get(name),
    }


def verified_archive(path: Path, kind: str) -> dict[str, Any]:
    """Hash release archive bytes freshly and enforce the published size and MD5."""
    size, expected = ARCHIVES[kind]
    md5, sha = hashlib.md5(), hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            count += len(chunk)
            if count > size:
                raise ValueError("Archive exceeds release size")
            md5.update(chunk)
            sha.update(chunk)
    if count != size or md5.hexdigest() != expected:
        raise ValueError("Archive does not match GuitarSet 1.1.0 release")
    return {"bytes": count, "md5": md5.hexdigest(), "sha256": sha.hexdigest()}


def archive_members(archive: zipfile.ZipFile, suffix: str) -> dict[str, str]:
    """Require 360 unique flat release members without extracting archive paths."""
    result = {}
    for info in archive.infolist():
        name = info.filename
        if info.is_dir() or not name.endswith(suffix):
            raise ValueError(f"Unexpected archive member: {name}")
        identity = name[: -len(suffix)]
        recording_identity(identity)
        if identity in result:
            raise ValueError("Duplicate recording member")
        result[identity] = name
    if len(result) != 360:
        raise ValueError("Expected all 360 GuitarSet recordings")
    return result


def bounded_member(archive: zipfile.ZipFile, name: str, limit: int) -> bytes:
    """Read one bounded member in memory, never materializing its archive path."""
    if archive.getinfo(name).file_size > limit:
        raise ValueError("Archive member exceeds decoded byte budget")
    with archive.open(name) as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("Archive member exceeds decoded byte budget")
    return payload


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Annotation coordinate must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Annotation coordinate must be finite")
    return result


def parse_annotation(payload: bytes, name: str) -> dict[str, Any]:
    """Convert six explicit string annotations with nearest MIDI semitone rounding.

    Fractional pitch estimates remain in provenance. Unsupported pitches and
    intervals fail admission instead of being silently clipped or repaired.
    """
    identity = recording_identity(name)
    jam = json.loads(payload)
    metadata = jam["file_metadata"]
    if metadata["title"] != name:
        raise ValueError("JAMS title does not match recording identity")
    duration = _number(metadata["duration"])
    if not 0 < duration <= 120:
        raise ValueError("Unsupported recording duration")
    strings = set()
    notes = []
    residuals = []
    for annotation in jam["annotations"]:
        if annotation["namespace"] != "note_midi":
            continue
        index = annotation["annotation_metadata"]["data_source"]
        if index not in {"0", "1", "2", "3", "4", "5"} or index in strings:
            raise ValueError("Expected unique explicit string indices 0 through 5")
        strings.add(index)
        string = int(index)
        for observation in annotation["data"]:
            start = _number(observation["time"])
            length = _number(observation["duration"])
            pitch = _number(observation["value"])
            fret = round(pitch) - STANDARD_E_TUNING[string]
            if not 0 <= fret < 20:
                raise ValueError("Annotation pitch is outside modeled fret range")
            if start < 0 or length <= 0 or start + length > duration + 1e-6:
                raise ValueError("Annotation interval exceeds recording")
            notes.append({"t": start, "d": length, "string": string, "fret": fret})
            residuals.append(abs(pitch - round(pitch)))
    if strings != {"0", "1", "2", "3", "4", "5"}:
        raise ValueError("Missing string annotation")
    notes.sort(key=lambda n: (n["t"], n["string"], n["fret"], n["d"]))
    return {
        **identity,
        "duration_seconds": duration,
        "annotation_sha256": hashlib.sha256(payload).hexdigest(),
        "notes": notes,
        "pitch_rounding": "nearest semitone, Python round ties to even",
        "max_pitch_residual_semitones": max(residuals, default=0.0),
        "human_reviewed_by_project": False,
    }


def partition_records(records: dict[str, dict[str, Any]]) -> dict[str, list[str]]:
    """Recompute fixed assignments and reject duplicate audio across partitions."""
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    ownership: dict[str, str] = {}
    for name, record in sorted(records.items()):
        source = record["source"]
        if source.get("partition_policy") != PARTITION_VERSION:
            raise ValueError("Cannot mix GuitarSet and other partition policies")
        identity = recording_identity(name)
        if source.get("guitarset_identity") != identity or identity["split"] is None:
            raise ValueError("Invalid or excluded GuitarSet partition identity")
        split = identity["split"]
        for key in ("source_sha256", "recording_sha256", "audio_sha256"):
            digest = source.get(key)
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Missing GuitarSet audio identity")
            if digest in ownership and ownership[digest] != split:
                raise ValueError("Shared audio across GuitarSet splits")
            ownership[digest] = split
        splits[split].append(name)
    return splits
