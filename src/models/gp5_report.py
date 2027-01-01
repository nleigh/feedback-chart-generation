"""Validate a specialist's conversion measurements against the reopened GP5."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.packaging.validation import MAX_DOCUMENT_BYTES


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class _Event(_Record):
    event: int = Field(gt=0)
    string: int
    fret: int
    attack_s: float
    release_s: float
    omitted: list[str]


class _Dropped(_Event):
    dropped: Literal["string_out_of_range", "attack_overflow"]


class _Changed(_Event):
    attack_shift_ms: float
    release_shift_ms: float
    gp5_fret: int
    gp5_midi: int
    ties: int = Field(ge=0)
    truncated: bool


class _Part(_Record):
    track: int
    name: str
    source_events: int = Field(ge=0)
    tie_segments: int = Field(ge=0)
    changes: list[_Changed | _Dropped]


class _Report(_Record):
    gp5_sha256: str
    source_bpm: float = Field(gt=0)
    gp5_bpm: int
    origin_s: float
    grid_denominator: Literal[32]
    parts: list[_Part]


def validate_gp5_report(source: Path | dict[str, Any], digest: str, song: Any) -> None:
    """Match report identity, tempo, tracks, event accounting and tied notes."""
    from src.formatting.gp5_exporter import _read_gp5_events

    if isinstance(source, Path):
        with source.open("rb") as stream:
            payload = stream.read(MAX_DOCUMENT_BYTES + 1)
        if len(payload) > MAX_DOCUMENT_BYTES:
            raise ValueError("GP5 report exceeds the document limit")
        report = _Report.model_validate_json(payload)
    else:
        report = _Report.model_validate(source)
    if report.gp5_sha256 != digest or report.gp5_bpm != song.tempo:
        raise ValueError("GP5 report does not match the export")
    for part, track in zip(report.parts, song.tracks, strict=True):
        details: dict[tuple[int, int], dict[str, Any]] = {}
        events = _read_gp5_events(track, details)
        dropped = sum(isinstance(row, _Dropped) for row in part.changes)
        if (
            part.track != track.number
            or part.name != track.name
            or part.source_events != len(events) + dropped
            or part.tie_segments != sum(item["ties"] for item in details.values())
            or len({row.event for row in part.changes}) != len(part.changes)
            or any(row.event > part.source_events for row in part.changes)
        ):
            raise ValueError("GP5 report disagrees with the parsed track")
