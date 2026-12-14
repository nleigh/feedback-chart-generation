from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator
from src.models.chart import CanonicalNote


class TabNote(BaseModel):
    """One timed guitar note predicted from an audio window."""

    model_config = ConfigDict(allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def normalize_coordinates(cls, value: Any) -> Any:
        """Use the canonical note coordinate contract at the prediction boundary."""
        if isinstance(value, dict):
            note = CanonicalNote.model_validate(value)
            return {
                **value,
                "time_seconds": note.t,
                "duration_seconds": note.d,
                "string": note.string,
                "fret": note.fret,
            }
        return value

    time_seconds: float = Field(ge=0.0)
    string: int = Field(ge=0, le=5)
    fret: int = Field(ge=0, le=24)
    duration_seconds: float = Field(default=0.0, ge=0.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    techniques: list[str] = Field(default_factory=list)


class TabWindowPrediction(BaseModel):
    """Versioned structured output contract for multimodal tab prediction."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    tuning: list[int] = Field(default_factory=lambda: [40, 45, 50, 55, 59, 64])
    tempo_bpm: float | None = Field(default=None, gt=0.0)
    notes: list[TabNote] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_tuning(self) -> TabWindowPrediction:
        """Require one MIDI pitch for each guitar string."""
        if len(self.tuning) != 6:
            raise ValueError("tuning must contain six MIDI pitches")
        return self
