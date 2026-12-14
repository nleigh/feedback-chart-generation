"""Portable model and artifact contracts for chart pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class AudioInput:
    """Prepared local recording and its sample format."""

    source: Path
    mix: Path
    sample_rate: int
    duration: float


@dataclass(frozen=True)
class StemBundle:
    """Time-aligned stem paths on the song timeline."""

    audio: AudioInput
    guitar: Path
    stems: dict[str, Path] = field(default_factory=dict)
    backend: str = "none"


@dataclass(frozen=True)
class NoteEvent:
    """A sounding pitch and its interval, measured in song seconds."""

    time: float
    duration: float
    midi: int
    string: int | None = None
    fret: int | None = None
    techniques: tuple[str, ...] = ()
    bend_points: tuple[tuple[float, float], ...] = ()

    def to_note(self) -> dict[str, Any]:
        """Convert an event to the specialist note dictionary."""
        note: dict[str, Any] = {"t": self.time, "d": self.duration, "midi": self.midi}
        if self.string is not None and self.fret is not None:
            note.update(string=self.string, fret=self.fret)
        if self.techniques:
            note["techniques"] = list(self.techniques)
        if self.bend_points:
            note["bend_points"] = [
                {"t": time, "v": value} for time, value in self.bend_points
            ]
        return note


@dataclass(frozen=True)
class TranscriptionDraft:
    """Detector or corroborator note events and artifact provenance."""

    notes: tuple[NoteEvent, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    midi: Path | None = None
    source_notes: list[dict[str, Any]] | None = None

    def as_notes(self) -> list[dict[str, Any]]:
        """Read note dictionaries with backend-specific metadata intact."""
        if self.source_notes is not None:
            return self.source_notes
        return [event.to_note() for event in self.notes]


@dataclass(frozen=True)
class RefinedArrangementBundle:
    """Finalized chart and audio data shared by exporters."""

    title: str
    artist: str
    duration: float
    beats: list[dict[str, Any]]
    arrangements: list[dict[str, Any]]
    meter: dict[str, Any] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)
    arrangement_documents: dict[str, dict[str, Any]] = field(default_factory=dict)
    stems: dict[str, Path] = field(default_factory=dict)
    sidecars: dict[str, bytes] = field(default_factory=dict)
    stem_name: str = "chart"


@dataclass(frozen=True)
class ExportArtifact:
    """A published artifact and its format identifier."""

    format: str
    path: Path
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PipelineConfig:
    """Overrides for the public stage contracts."""

    ingestor: str = "local_audio"
    separator: str | None = None
    pitch_transcriber: str | None = None
    corroborator: str | None = None
    fret_decoder: str = "audiofret_viterbi"
    technique_classifier: str = "neural_mlp"
    exporters: tuple[str, ...] = ("feedpak", "musicxml")
    max_notes_per_chunk: int | None = None
    stage1_window_seconds: int = 10
    bpm: float = 120.0
    open_midi: tuple[int, ...] = (40, 45, 50, 55, 59, 64)
    capo: int = 0
    audiofret_checkpoint: Path | None = None
    stage1_checkpoint: Path | None = None
    muscriptor_checkpoint: Path | None = None
    technique_head_checkpoint: Path | None = None
    fixed_tuning: tuple[int, ...] | None = None
    input_midi: Path | None = None


@runtime_checkable
class AudioIngestor(Protocol):
    """Prepare a local recording for the pipeline."""

    name: str
    supported_extensions: tuple[str, ...]

    def prepare(self, source: Path, work_dir: Path) -> AudioInput:
        """Prepare an aligned audio input."""


@runtime_checkable
class StemSeparator(Protocol):
    """Produce time-aligned audio roles."""

    name: str

    def separate(self, audio: AudioInput, work_dir: Path) -> StemBundle:
        """Separate one prepared recording."""


@runtime_checkable
class PitchTranscriber(Protocol):
    """Produce a draft transcription."""

    name: str

    def transcribe(
        self, stems: StemBundle, work_dir: Path, config: PipelineConfig
    ) -> TranscriptionDraft:
        """Transcribe the guitar stem."""


@runtime_checkable
class NoteCorroborator(Protocol):
    """Supply secondary pitch evidence."""

    name: str

    def corroborate(
        self, stems: StemBundle, draft: TranscriptionDraft, work_dir: Path
    ) -> TranscriptionDraft:
        """Return notes that corroborate the draft."""


@runtime_checkable
class FretboardDecoder(Protocol):
    """Decode pitch candidates into string/fret notes."""

    name: str

    def decode(
        self,
        draft: TranscriptionDraft,
        stems: StemBundle,
        work_dir: Path,
        config: PipelineConfig,
    ) -> list[dict[str, Any]]:
        """Pick playable fretboard coordinates."""


@runtime_checkable
class TechniqueClassifier(Protocol):
    """Decorate chart events with supported playing techniques."""

    name: str

    def classify(
        self, notes: list[dict[str, Any]], stems: StemBundle
    ) -> list[dict[str, Any]]:
        """Classify the techniques used by the notes."""


@runtime_checkable
class ChartExporter(Protocol):
    """Publish a finalized chart in one format."""

    name: str

    def export(
        self, bundle: RefinedArrangementBundle, output_dir: Path, config: PipelineConfig
    ) -> ExportArtifact:
        """Write and validate a chart artifact."""
