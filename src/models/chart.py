"""Canonical typed schemas for guitar chart arrangements, notes, and chord templates."""

from __future__ import annotations

import math
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NOTE_CONTRACT_VERSION = "canonical-note-coordinates-v1"
QA_CONFIDENCE_CONTRACT_VERSION = "explicit-qa-confidence-v1"
NOTE_ALIASES = {
    "t": ("t", "time", "time_seconds"),
    "d": ("d", "sus", "sustain", "duration", "duration_seconds"),
    "string": ("string", "s"),
    "fret": ("fret", "f"),
}

STANDARD_E_TUNING: list[int] = [40, 45, 50, 55, 59, 64]


class Tuning(BaseModel):
    """Guitar string tuning configuration relative to Standard E."""

    offsets: list[int] = Field(
        default_factory=lambda: [0, 0, 0, 0, 0, 0],
        description="Semitone offsets for strings 0 through 5 from Standard E.",
    )
    name: str = Field(
        default="Standard E", description="Tuning name (e.g. Drop D, E Flat)."
    )

    @field_validator("offsets")
    @classmethod
    def validate_string_count(cls, v: list[int]) -> list[int]:
        """Ensure tuning provides exactly six string offsets."""
        if len(v) != 6:
            raise ValueError("Tuning must specify exactly 6 string offsets")
        return v

    def get_open_midi_pitches(self) -> list[int]:
        """Compute the open-string MIDI pitches for all 6 strings."""
        return [base + offset for base, offset in zip(STANDARD_E_TUNING, self.offsets)]


class CanonicalChordTemplate(BaseModel):
    """Template definition for guitar chord fingerings."""

    chord_id: int = Field(
        ..., ge=0, description="Unique integer ID of the chord template."
    )
    name: str = Field(default="", description="Chord display name (e.g. A5, Gmaj7).")
    frets: list[int] = Field(
        default_factory=lambda: [-1] * 6,
        description="Fret number for strings 0-5 (-1 indicates unplayed/muted string).",
    )
    fingers: list[int] = Field(
        default_factory=lambda: [-1] * 6,
        description="Fingering index for strings 0-5 (-1 indicates no finger assigned).",
    )

    @field_validator("frets", "fingers")
    @classmethod
    def validate_six_strings(cls, v: list[int]) -> list[int]:
        """Ensure chord definitions specify exactly 6 strings."""
        if len(v) != 6:
            raise ValueError("Chord template frets and fingers must have length 6")
        return v


class CanonicalBendPoint(BaseModel):
    """One bend-curve sample at an absolute song time, in semitones."""

    t: float = Field(ge=0.0)
    v: float = Field(ge=0.0)

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")


class CanonicalNote(BaseModel):
    """Canonical representation of a single guitar note event."""

    t: float = Field(..., ge=0.0, description="Start time of the note in seconds.")
    d: float = Field(default=0.0, ge=0.0, description="Duration (sustain) in seconds.")
    string: int = Field(..., ge=0, le=5, description="Guitar string index (0-5).")
    fret: int = Field(
        ..., ge=0, le=24, description="Fret number (0-24, resolving 20 vs 24 limit)."
    )
    expectedMidi: float | None = Field(
        default=None, description="Expected MIDI pitch value."
    )
    chord_id: int | None = Field(
        default=None, description="Optional chord grouping identifier."
    )
    techniques: list[str] = Field(
        default_factory=list,
        description="Technique flags including bend, slide, hammer_on, pull_off, vibrato, palm_mute, harmonic (natural), harmonic_pinch, accent, and link_next.",
    )
    bend_value: float | None = Field(
        default=None, ge=0.0, description="Half-step pitch bend amount."
    )
    bend_points: list[CanonicalBendPoint] = Field(default_factory=list)
    slide_to_fret: int | None = Field(
        default=None, ge=0, le=24, description="Target fret for slides."
    )

    @model_validator(mode="before")
    @classmethod
    def map_aliases(cls, data: Any) -> Any:
        """Normalize equivalent coordinate aliases and reject ambiguity or booleans."""
        if not isinstance(data, Mapping):
            return data
        mapped = dict(data)
        for field, aliases in NOTE_ALIASES.items():
            supplied = [mapped[key] for key in aliases if key in mapped]
            if not supplied:
                continue
            if any(isinstance(value, bool) for value in supplied):
                raise ValueError("Boolean note coordinates are invalid")
            try:
                values = [float(value) for value in supplied]
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid note coordinate: {field}") from exc
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Note coordinates must be finite")
            if any(value != values[0] for value in values[1:]):
                raise ValueError(f"Conflicting note aliases: {field}")
            for alias in aliases:
                mapped.pop(alias, None)
            mapped[field] = supplied[0]
        return mapped

    @model_validator(mode="after")
    def validate_finite_end(self) -> CanonicalNote:
        """Reject intervals whose finite coordinates overflow at their endpoint."""
        if not math.isfinite(self.t + self.d):
            raise ValueError("Note interval end must be finite")
        if self.bend_points:
            if self.d <= 0:
                raise ValueError("Bend curves require positive note duration")
            times = [point.t for point in self.bend_points]
            tolerance = 2 * max(math.ulp(self.t), math.ulp(self.t + self.d))
            if any(
                t < self.t - tolerance or t > self.t + self.d + tolerance for t in times
            ):
                raise ValueError("Bend points must lie within the note interval")
            if any(a >= b for a, b in zip(times, times[1:])):
                raise ValueError("Bend point times must be strictly increasing")
        return self

    model_config = ConfigDict(
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "t": 1.5,
                "d": 0.25,
                "string": 0,
                "fret": 5,
                "expectedMidi": 45.0,
                "techniques": ["hammer_on"],
            }
        },
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert note to standard pipeline dictionary format."""
        result: dict[str, Any] = {
            "time": self.t,
            "sustain": self.d,
            "string": self.string,
            "fret": self.fret,
        }
        if self.expectedMidi is not None:
            result["expectedMidi"] = self.expectedMidi
        if self.chord_id is not None:
            result["chord_id"] = self.chord_id
        if self.techniques:
            result["techniques"] = list(self.techniques)
        if self.bend_value is not None:
            result["bend_value"] = self.bend_value
        if self.bend_points:
            result["bend_points"] = [point.model_dump() for point in self.bend_points]
        if self.slide_to_fret is not None:
            result["slide_to_fret"] = self.slide_to_fret
        return result


def normalize_note_coordinates(note: Mapping[str, Any]) -> dict[str, Any]:
    """Validate note coordinates and preserve metadata in the pipeline wire shape."""
    mapped = CanonicalNote.map_aliases(note)
    canonical = CanonicalNote.model_validate(mapped)
    result = {key: value for key, value in mapped.items() if key not in {"t", "d"}}
    result.update(
        time=canonical.t, sus=canonical.d, string=canonical.string, fret=canonical.fret
    )
    return result


NoteEvent = CanonicalNote


class CanonicalArrangement(BaseModel):
    """Canonical model for a complete guitar arrangement chart."""

    title: str = Field(default="", description="Song title.")
    artist: str = Field(default="", description="Song artist.")
    arrangement_name: str = Field(
        default="Lead", description="Arrangement name (Lead, Rhythm, Bass)."
    )
    tuning: Tuning = Field(default_factory=Tuning, description="Tuning offsets.")
    capo: int = Field(default=0, ge=0, le=12, description="Capo fret position.")
    cent_offset: float = Field(
        default=0.0, description="Fine-tuning detuning offset in cents."
    )
    difficulty: int | None = Field(
        default=None, description="Selected difficulty level."
    )
    max_fret: int = Field(
        default=24, ge=12, le=24, description="Maximum playable fret on fretboard."
    )
    notes: list[CanonicalNote] = Field(
        default_factory=list, description="Ordered note events."
    )
    chord_templates: list[CanonicalChordTemplate] = Field(
        default_factory=list, description="Defined chord templates."
    )

    def to_note_dicts(self, max_frets: int | None = None) -> list[dict[str, Any]]:
        """Return notes as dictionaries, optionally filtering frets >= max_frets."""
        results: list[dict[str, Any]] = []
        for note in self.notes:
            if max_frets is not None and note.fret >= max_frets:
                continue
            results.append(note.to_dict())
        return results


def _qa_confidence(value: Any) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 1
        or not math.isfinite(value)
    ):
        raise ValueError("QA confidence must be an explicit finite number in [0, 1]")
    return float(value)


class QAChartCorrection(BaseModel):
    """A strictly typed DTO representing a set of corrections for a guitar chart."""

    corrections: list[NoteEvent] = Field(
        ..., description="List of corrected note events."
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Overall confidence of the QA model (0.0 to 1.0).",
    )
    reasoning: str = Field(..., description="Explanation for the applied corrections.")
    _validate_confidence = field_validator("confidence", mode="before")(_qa_confidence)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "corrections": [
                    {
                        "t": 1.5,
                        "d": 0.25,
                        "string": 0,
                        "fret": 5,
                        "expectedMidi": 45.0,
                    }
                ],
                "confidence": 0.95,
                "reasoning": "Shifted the note from 4th fret to 5th fret based on audio harmonic evidence.",
            }
        }
    )


class QANoteModification(BaseModel):
    """A sparse field-level edit to one note of the window-local chart.

    ``index`` addresses the note's position in the local chart list sent
    with the QA prompt. Only non-null fields are applied.
    """

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    @field_validator("index", "fret", "d", "string", mode="before")
    @classmethod
    def reject_boolean_coordinate(cls, value: Any) -> Any:
        """Reject booleans in sparse coordinate edits."""
        if isinstance(value, bool):
            raise ValueError("Boolean note coordinates are invalid")
        return value

    index: int = Field(..., ge=0, description="Position in the local chart list.")
    fret: int | None = Field(default=None, ge=0, le=24)
    d: float | None = Field(default=None, ge=0.0)
    string: int | None = Field(default=None, ge=0, le=5)


class QAChartPatch(BaseModel):
    """A diff of the window-local chart: remove, modify, and add notes.

    Empty patch (no removals, modifications, or additions) means the local
    chart is already correct. Note times in ``added_notes`` are relative to
    the window start, matching the local chart convention.
    """

    removed_indices: list[int] = Field(default_factory=list)
    modifications: list[QANoteModification] = Field(default_factory=list)
    added_notes: list[NoteEvent] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    reasoning: str = Field(default="")
    _validate_confidence = field_validator("confidence", mode="before")(_qa_confidence)

    @field_validator("removed_indices", mode="before")
    @classmethod
    def validate_removal_indices(cls, value: Any) -> Any:
        """Require explicit nonnegative integer removal indices."""
        if not isinstance(value, list) or any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0
            for index in value
        ):
            raise ValueError("Removal indices must be nonnegative integers")
        return value

    model_config = ConfigDict(
        allow_inf_nan=False,
        extra="forbid",
        json_schema_extra={
            "example": {
                "removed_indices": [3],
                "modifications": [{"index": 0, "fret": 5}],
                "added_notes": [{"t": 2.1, "d": 0.25, "string": 1, "fret": 7}],
                "confidence": 0.9,
                "reasoning": "Removed a spurious onset, fixed one fret, added a missed note.",
            }
        },
    )
