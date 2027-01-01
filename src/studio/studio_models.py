"""Request and note schemas for the FeedBack chart editor."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.models.tuning import STANDARD_OPEN_MIDI
from src.studio.pulse import PulseChoice


class StudioNote(BaseModel):
    """Canonical editable note representation inside the Collaborative Chart Studio."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "n-0001",
                "t": 48.125,
                "d": 0.25,
                "string": 3,
                "fret": 7,
                "midi": 62,
                "noteName": "D4",
                "layer": "lead_foreground",
                "techniques": [],
                "valid_positions": [[1, 17], [2, 12], [3, 7], [4, 3]],
            }
        }
    )

    id: str
    t: float
    d: float
    string: int = Field(ge=0, le=5)
    fret: int = Field(ge=0, le=24)
    midi: int
    noteName: str
    layer: str = "lead_foreground"
    techniques: list[str] = Field(default_factory=list)
    slide_to_fret: int | None = None
    bend_value: float | None = None
    valid_positions: list[list[int]] = Field(default_factory=list)


class StudioEditRequest(BaseModel):
    """Collaborative musician edit request against a loaded studio chart."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "action": "propagate_fret_anchor",
                "notes": [],
                "open_midi": [40, 45, 50, 55, 59, 64],
                "region_start": 66.0,
                "region_end": 70.0,
                "target_fret_center": 10.5,
                "similarity_threshold": 0.78,
            }
        }
    )

    action: Literal[
        "remove_notes",
        "shift_octave",
        "change_string_fret",
        "naturalize_chords",
        "set_layer",
        "delete_layer",
        "propagate_fret_anchor",
        "propagate_loop_template",
        "build_loop_intro",
        "repeat_voicing",
    ]
    notes: list[dict[str, Any]]
    open_midi: list[int] = Field(default_factory=lambda: list(STANDARD_OPEN_MIDI))
    source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    arrangement_id: str = "lead"
    repeat_ids: list[str] = Field(default_factory=list, max_length=512)
    repeat_preview: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    note_ids: list[str] = Field(default_factory=list)
    region_start: float | None = None
    region_end: float | None = None
    delta_semitones: int = 12
    target_string: int | None = Field(default=None, ge=0, le=5)
    target_fret: int | None = Field(default=None, ge=0, le=24)
    layer: Literal[
        "lead_foreground",
        "loop_accompaniment",
        "loop_build_rhythm",
        "loop_build_bass",
        "vocal_to_guitar",
    ] = "lead_foreground"
    target_fret_center: float | None = Field(default=None, ge=0.0, le=22.0)
    similarity_threshold: float = Field(default=0.78, ge=0.35, le=0.99)
    max_fret: int = Field(default=22, ge=12, le=24)
    allow_cluster_simplification: bool = False


class StudioExportRequest(BaseModel):
    """Validated .feedpak export and optional FeedBack library sync request."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "notes": [],
                "beats": [{"time": 0.5, "measure": 1}],
                "title": "Open Guitar Study",
                "artist": "Example Artist",
                "arrangement_name": "Lead / Solo Guitar (Studio Edited)",
                "open_midi": [40, 45, 50, 55, 59, 64],
                "capo": 0,
                "include_loop_arrangement": False,
                "sync_feedback": True,
                "output_stem": "Example Artist - Open Guitar Study (Studio)",
            }
        }
    )

    source_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    notes: list[dict[str, Any]]
    event_parents: dict[str, list[str]] = Field(default_factory=dict)
    pulse_choice: PulseChoice | None = None
    beats: list[dict[str, Any]] = Field(default_factory=list)
    title: str | None = None
    artist: str | None = None
    arrangement_id: str = "lead"
    arrangement_name: str = "Lead / Solo Guitar (Studio)"
    open_midi: list[int] = Field(default_factory=lambda: list(STANDARD_OPEN_MIDI))
    capo: int = Field(default=0, ge=0, le=12)
    include_loop_arrangement: bool = False
    sync_feedback: bool = False
    output_stem: str | None = None
    qa_mode: Literal["none", "local", "frontier", "both"] = "none"


class StudioQARequest(BaseModel):
    """Request to audit a loaded studio chart for Stage 8-9 Local/Frontier/Both QA."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "qa_mode": "both",
                "notes": [],
                "open_midi": [40, 45, 50, 55, 59, 64],
                "title": "Open Guitar Study",
                "artist": "Example Artist",
            }
        }
    )

    qa_mode: Literal["none", "local", "frontier", "both"] = "both"
    notes: list[dict[str, Any]] = Field(default_factory=list)
    open_midi: list[int] = Field(
        default_factory=lambda: list(STANDARD_OPEN_MIDI), min_length=4, max_length=6
    )
    region_start: float | None = Field(default=None, allow_inf_nan=False)
    region_end: float | None = Field(default=None, allow_inf_nan=False)
    title: str = "Studio Chart"
    artist: str = "Unknown Artist"

    @field_validator("open_midi")
    @classmethod
    def validate_tuning(cls, tuning: list[int]) -> list[int]:
        """Require one pitch per bass or guitar string."""
        if len(tuning) not in (4, 6):
            raise ValueError("Expected four or six strings")
        return tuning
