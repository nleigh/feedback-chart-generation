"""Resolve built-in and local chart preset options."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.pipeline.chart_options import BUILTIN_PRESETS
from src.pipeline.contracts import PipelineConfig
from src.pipeline.registry import PipelineRegistry, Stage, default_registry


class PipelinePresetConfig(BaseModel):
    """Declarative model choices and optional overrides for one chart run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = ""
    ingestor: str = "local_audio"
    separator: str | None = None
    stage1_backend: str | None = None
    corroborator: str | None = None
    fret_decoder: str = "audiofret_viterbi"
    technique_classifier: str = "neural_mlp"
    exporters: tuple[str, ...] = ("feedpak", "musicxml")
    qa_mode: Literal["none", "local", "frontier", "both"] | None = None
    drums_mode: Literal["auto", "on", "off"] = "off"
    piano_mode: Literal["auto", "on", "off"] = "off"
    karaoke_mode: Literal["auto", "on", "off"] = "off"
    max_notes_per_chunk: int | None = Field(default=None, ge=1)
    stage1_window_seconds: int = Field(default=10, ge=2, le=10)

    @field_validator("exporters")
    @classmethod
    def validate_exporters(cls, exporters: tuple[str, ...]) -> tuple[str, ...]:
        """Require a nonempty set of distinct formats."""
        if (
            not exporters
            or any(not name for name in exporters)
            or len(set(exporters)) != len(exporters)
        ):
            raise ValueError("Choose one or more distinct exporters")
        return exporters

    def pipeline_config(
        self, registry: PipelineRegistry | None = None
    ) -> PipelineConfig:
        """Validate configured model IDs against a registry and map legacy separator aliases."""
        registry = registry if registry is not None else default_registry()
        separator = (
            {"roformer": "bs_roformer", "demucs": "htdemucs_6s"}.get(
                self.separator or "", self.separator
            )
            if self.separator is not None
            else None
        )
        selected: list[tuple[Stage, str | None]] = [
            ("ingestor", self.ingestor),
            ("separator", separator if separator != "auto" else None),
            ("pitch_transcriber", self.stage1_backend),
            ("corroborator", self.corroborator),
            ("fret_decoder", self.fret_decoder),
            ("technique_classifier", self.technique_classifier),
            *(("exporter", name) for name in self.exporters),
        ]
        for stage, name in selected:
            if name is not None and not registry.contains(stage, name):
                raise ValueError(f"Unknown {stage}: {name}")
        return PipelineConfig(
            ingestor=self.ingestor,
            separator=separator,
            pitch_transcriber=self.stage1_backend,
            corroborator=self.corroborator,
            fret_decoder=self.fret_decoder,
            technique_classifier=self.technique_classifier,
            exporters=self.exporters,
            max_notes_per_chunk=self.max_notes_per_chunk,
            stage1_window_seconds=self.stage1_window_seconds,
        )


def load_preset(
    name: str = "default", path: Path | None = None, **overrides: Any
) -> PipelinePresetConfig:
    """Merge a built-in preset, optional local YAML, and explicit caller overrides."""
    if name not in BUILTIN_PRESETS:
        raise ValueError(f"Unknown pipeline preset: {name}")
    resource = files("src.pipeline").joinpath("presets").joinpath(f"{name}.yaml")
    builtin = _parse_yaml(resource.read_text(encoding="utf-8"))
    local = (
        {}
        if path is None
        else _parse_yaml(path.read_text(encoding="utf-8")).model_dump(
            exclude_unset=True
        )
    )
    return PipelinePresetConfig.model_validate(
        builtin.model_dump()
        | local
        | {key: value for key, value in overrides.items() if value is not None}
    )


def _parse_yaml(text: str) -> PipelinePresetConfig:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid pipeline YAML: {exc}") from exc
    return PipelinePresetConfig.model_validate(data)


def describe_presets() -> list[dict[str, Any]]:
    """List the built-in preset names and their model and export selection."""
    return [
        {"id": name, **load_preset(name).model_dump(mode="json")}
        for name in BUILTIN_PRESETS
    ]
