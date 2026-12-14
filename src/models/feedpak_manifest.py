from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ArrangementManifest(BaseModel):
    """Manifest entry describing a serialized song arrangement."""

    model_config = ConfigDict(extra="allow")

    file: str | None = None
    name: str
    type: Literal["lead", "rhythm", "bass", "vocals", "piano", "drums"] = "lead"
    tuning: list[int] = Field(default_factory=lambda: [0, 0, 0, 0, 0, 0])
    capo: int = Field(default=0, ge=0, le=24)
    notation: str | None = None
    drum_tab: str | None = None

    @model_validator(mode="after")
    def validate_tuning(self) -> ArrangementManifest:
        """Require six-string tuning for guitar arrangements."""
        if self.type not in {"bass", "vocals", "piano", "drums"} and (
            len(self.tuning) != 6
        ):
            raise ValueError("Guitar arrangement tuning must contain six offsets")
        return self


class StemManifest(BaseModel):
    """Manifest entry describing an audio stem."""

    model_config = ConfigDict(extra="allow")

    id: str
    file: str
    default: bool = False


class StemSeparationProvenance(BaseModel):
    """Provenance for generated audio stems."""

    engine: str = "demucs"
    model: str = "htdemucs_6s"
    version: str = "1.0.0"


class ModelProvenance(BaseModel):
    """Reproducibility metadata for a model used to generate a chart."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runtime: str
    quantization: str | None = None
    adapter_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    prompt_version: str | None = None
    schema_version: str | None = None
    artifact_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    checkpoint_qualification: Literal["qualified", "unqualified", "unverified"] = (
        "unverified"
    )


class FeedPakManifest(BaseModel):
    """Canonical FeedPak v2 manifest schema."""

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    format_version: Literal["2.0"] = "2.0"
    title: str = ""
    artist: str = ""
    album: str | None = None
    year: int | None = None
    track: int | None = None
    disc: int | None = None
    genres: list[str] | None = None
    authors: list[dict[str, Any]] | None = None
    mbid: str | None = None
    isrc: str | None = None
    cover: str | None = None
    song_timeline: str | None = None
    keys: str | None = None
    lyrics: str | None = None
    lyrics_source: str | None = None
    vocal_pitch: str | None = None
    drum_tab: str | None = None
    duration: float = Field(default=0.0, ge=0.0)
    arrangements: list[ArrangementManifest] = Field(default_factory=list)
    stems: list[StemManifest] = Field(default_factory=list)
    stem_separation: StemSeparationProvenance = Field(
        default_factory=StemSeparationProvenance
    )
    model_provenance: list[ModelProvenance] | None = None
    tones: list[dict[str, Any]] | None = None
    sections: list[dict[str, Any]] | None = None

    def publication_errors(self) -> list[str]:
        """Return errors that prevent publishing this manifest."""
        errors: list[str] = []
        if not self.title.strip():
            errors.append("Manifest title is required")
        if not self.artist.strip():
            errors.append("Manifest artist is required")
        if self.duration < 0:
            errors.append("Manifest duration must be non-negative")
        if not self.arrangements:
            errors.append("At least one arrangement is required")
        elif not all(
            hasattr(a, "id") and hasattr(a, "file") for a in self.arrangements
        ):
            errors.append("All arrangements must have an 'id' and 'file' field")
        if not self.stems:
            errors.append("At least one stem is required")
        elif not all(hasattr(s, "id") and hasattr(s, "file") for s in self.stems):
            errors.append("All stems must have an 'id' and 'file' field")
        if self.model_provenance is not None and len(self.model_provenance) == 0:
            errors.append("model_provenance list cannot be empty if provided")
        return errors
