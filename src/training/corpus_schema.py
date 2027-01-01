"""Versioned specialist corpus records shared by preparation, training and evaluation."""

from __future__ import annotations

import json
import unicodedata
from hashlib import file_digest
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Split = Literal["train", "val", "test"]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def sha256(path: Path) -> str:
    """Hash the current bytes of a corpus artifact."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def artist_key(identity: str) -> str:
    """Canonicalize artist metadata without using filenames as identity evidence."""
    normalized = unicodedata.normalize("NFKD", identity.casefold())
    key = "".join(char for char in normalized if char.isalnum())
    if not key:
        raise ValueError("Artist or performer identity is required")
    return key


class CorpusNote(BaseModel):
    """One sounding note with low-to-high guitar string numbering."""

    model_config = ConfigDict(allow_inf_nan=False, extra="allow")
    start: float = Field(ge=0)
    duration: float = Field(gt=0)
    pitch: int = Field(ge=0, le=127)
    string: int = Field(ge=0, le=5)
    fret: int = Field(ge=0, le=24)
    techniques: list[str] = Field(default_factory=list)
    bend_points: list[dict[str, float]] = Field(default_factory=list)

    def chart_note(self) -> dict[str, Any]:
        """Convert the training note into the canonical chart coordinates."""
        return {
            "t": self.start,
            "d": self.duration,
            "midi": self.pitch,
            "string": self.string,
            "fret": self.fret,
            "techniques": self.techniques,
            "bend_points": self.bend_points,
        }


class CorpusAnnotations(BaseModel):
    """The annotation document consumed by the specialist trainers."""

    model_config = ConfigDict(allow_inf_nan=False, extra="allow")
    version: Literal[1] = 1
    song_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]
    duration_sec: float = Field(gt=0)
    effective_open_midi: list[Annotated[int, Field(ge=0, le=127)]] = Field(
        min_length=6, max_length=6
    )
    lead_notes: list[CorpusNote] = Field(min_length=1)
    rhythm_only_notes: list[CorpusNote] = Field(default_factory=list)
    lag_audit: dict[str, Any]
    capo: int = Field(default=0, ge=0, le=24)
    artist: str = ""
    tuning_high_to_low: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_intervals(self) -> CorpusAnnotations:
        """Reject invalid pitches or intervals before they become training labels."""
        for note in self.lead_notes + self.rhythm_only_notes:
            if note.start + note.duration > self.duration_sec + 1e-6:
                raise ValueError("Annotation exceeds the recording duration")
            if note.pitch != self.effective_open_midi[note.string] + note.fret:
                raise ValueError("Annotation pitch disagrees with the effective tuning")
        return self


def validate_source_groups(rows: list[dict[str, Any]]) -> None:
    """Check declared family and performer evidence across all loaded manifests."""
    from src.training.open_technique_corpora import matches_dataset

    owners: dict[tuple[str, str], str] = {}
    for row in rows:
        split = row.get("split")
        for key in ("dataset", "dataset_id", "corpus", "source_dataset"):
            value = row.get(key)
            if (
                isinstance(value, str)
                and matches_dataset(value, "IDMT-SMT-Chords", "7544213")
                and split != "test"
            ):
                raise ValueError("IDMT-SMT-Chords is for evaluation only")
        if row.get("evaluation_only") and split != "test":
            raise ValueError("Source is for evaluation only")
        for field in (
            "source_sha256",
            "audio_sha256",
            "guitar_16k_sha256",
            "archive_sha256",
        ):
            digest = row.get(field)
            if isinstance(digest, str) and digest and split:
                if owners.setdefault(("audio", digest.casefold()), split) != split:
                    raise ValueError("Artist or audio crosses corpus partitions")
        for field in ("source_family", "artist_key", "artist"):
            identity = row.get(field)
            if identity is None:
                continue
            if not isinstance(identity, str) or not identity.strip():
                raise ValueError("Empty recording or performer identity")
            kind = "family" if field == "source_family" else "artist"
            normalized = (
                unicodedata.normalize("NFKC", identity).strip().casefold()
                if kind == "family"
                else artist_key(identity)
            )
            if split and owners.setdefault((kind, normalized), split) != split:
                raise ValueError("Artist or audio crosses corpus partitions")


class CorpusSongRecord(BaseModel):
    """One admitted song with the existing training manifest field names."""

    model_config = ConfigDict(extra="allow")
    version: Literal[1] = 1
    song_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]
    artist: str
    artist_key: str
    title: str
    split: Split
    guitar_16k: Path
    guitar_22k: Path
    annotations: Path
    audio_sha256: Digest
    source_sha256: Digest
    annotation_sha256: Digest
    guitar_16k_sha256: Digest
    archive_sha256: Digest | None = None
    lag_audit: dict[str, Any]
    duration_sec: float | None = None
    open_midi: list[int] | None = None
    effective_open_midi: list[int] | None = None
    capo: int = 0
    n_lead_notes: int | None = None
    n_rhythm_only_notes: int | None = None
    alignment: dict[str, Any] | None = None

    def verify_artifacts(self) -> None:
        """Require the exact training audio and annotations recorded at admission."""
        for path, digest in (
            (self.guitar_16k, self.guitar_16k_sha256),
            (self.guitar_22k, self.audio_sha256),
            (self.annotations, self.annotation_sha256),
        ):
            if not path.is_file() or sha256(path) != digest:
                raise ValueError(f"Missing or changed corpus artifact: {path}")


class CorpusManifest(BaseModel):
    """Validate the legacy JSON array with versioned per-song records."""

    songs: list[CorpusSongRecord] = Field(min_length=1)

    @model_validator(mode="after")
    def check_partitions(self) -> CorpusManifest:
        """Keep artist identities and audio bytes in just one partition."""
        validate_source_groups([song.model_dump() for song in self.songs])
        ownership: dict[str, Split] = {}
        song_ids: set[str] = set()
        for song in self.songs:
            if song.song_id in song_ids:
                raise ValueError(f"Duplicate song ID: {song.song_id}")
            song_ids.add(song.song_id)
            if (
                artist_key(song.artist_key) != song.artist_key
                or artist_key(song.artist) != song.artist_key
            ):
                raise ValueError(f"Artist key is inconsistent for {song.song_id}")
            for identity in (
                f"artist:{song.artist_key}",
                song.audio_sha256,
                song.source_sha256,
                song.guitar_16k_sha256,
            ):
                if ownership.setdefault(identity, song.split) != song.split:
                    raise ValueError(
                        f"Artist or audio crosses corpus partitions: {song.song_id}"
                    )
        return self

    @classmethod
    def read(cls, location: Path) -> CorpusManifest:
        """Resolve relative paths from the manifest's location."""
        path = location / "corpus_manifest.json" if location.is_dir() else location
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("Expected a corpus manifest JSON array")
        songs = []
        for row in rows:
            song = CorpusSongRecord.model_validate(row)
            songs.append(
                song.model_copy(
                    update={
                        key: (path.parent / value).resolve()
                        for key, value in (
                            ("guitar_16k", song.guitar_16k),
                            ("guitar_22k", song.guitar_22k),
                            ("annotations", song.annotations),
                        )
                    }
                )
            )
        return cls(songs=songs)
