"""Lazy stage registry and opt-in discovery of installed plugins."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any, Literal, TypeVar, overload

from src.pipeline.contracts import (
    AudioIngestor,
    ChartExporter,
    FretboardDecoder,
    NoteCorroborator,
    PipelineConfig,
    PitchTranscriber,
    StemSeparator,
    TechniqueClassifier,
)

Stage = Literal[
    "ingestor",
    "separator",
    "pitch_transcriber",
    "corroborator",
    "fret_decoder",
    "technique_classifier",
    "exporter",
]
Component = (
    AudioIngestor
    | StemSeparator
    | PitchTranscriber
    | NoteCorroborator
    | FretboardDecoder
    | TechniqueClassifier
    | ChartExporter
)
_STAGE_TYPES: dict[Stage, type] = {
    "ingestor": AudioIngestor,
    "separator": StemSeparator,
    "pitch_transcriber": PitchTranscriber,
    "corroborator": NoteCorroborator,
    "fret_decoder": FretboardDecoder,
    "technique_classifier": TechniqueClassifier,
    "exporter": ChartExporter,
}
logger = logging.getLogger(__name__)
T = TypeVar("T", bound=Component)


@dataclass(frozen=True)
class _Registration:
    factory: Callable[[], Component]
    description: str
    readiness: Callable[[], bool] | None


class PipelineRegistry:
    """Register factories and instantiate only the component a run selects."""

    def __init__(self) -> None:
        self._stages: dict[Stage, dict[str, _Registration]] = {
            stage: {} for stage in _STAGE_TYPES
        }

    def _register(
        self,
        stage: Stage,
        name: str,
        factory: Callable[[], T],
        description: str,
        readiness: Callable[[], bool] | None,
    ) -> None:
        if not name or name in self._stages[stage]:
            raise ValueError(f"Invalid or duplicate {stage} ID: {name!r}")
        self._stages[stage][name] = _Registration(factory, description, readiness)

    def register_ingestor(
        self,
        name: str,
        factory: Callable[[], AudioIngestor],
        *,
        description: str = "",
        readiness: Callable[[], bool] | None = None,
    ) -> None:
        """Register a local audio reader."""
        self._register("ingestor", name, factory, description, readiness)

    def register_separator(
        self,
        name: str,
        factory: Callable[[], StemSeparator],
        *,
        description: str = "",
        readiness: Callable[[], bool] | None = None,
    ) -> None:
        """Register a stem separation backend."""
        self._register("separator", name, factory, description, readiness)

    def register_pitch_transcriber(
        self,
        name: str,
        factory: Callable[[], PitchTranscriber],
        *,
        description: str = "",
        readiness: Callable[[], bool] | None = None,
    ) -> None:
        """Register a pitch detection backend."""
        self._register("pitch_transcriber", name, factory, description, readiness)

    def register_corroborator(
        self,
        name: str,
        factory: Callable[[], NoteCorroborator],
        *,
        description: str = "",
        readiness: Callable[[], bool] | None = None,
    ) -> None:
        """Register a secondary pitch model."""
        self._register("corroborator", name, factory, description, readiness)

    def register_fret_decoder(
        self,
        name: str,
        factory: Callable[[], FretboardDecoder],
        *,
        description: str = "",
        readiness: Callable[[], bool] | None = None,
    ) -> None:
        """Register a fretboard decoder."""
        self._register("fret_decoder", name, factory, description, readiness)

    def register_technique_classifier(
        self,
        name: str,
        factory: Callable[[], TechniqueClassifier],
        *,
        description: str = "",
        readiness: Callable[[], bool] | None = None,
    ) -> None:
        """Register a technique classifier."""
        self._register("technique_classifier", name, factory, description, readiness)

    def register_exporter(
        self,
        name: str,
        factory: Callable[[], ChartExporter],
        *,
        description: str = "",
        readiness: Callable[[], bool] | None = None,
    ) -> None:
        """Register a chart file writer."""
        self._register("exporter", name, factory, description, readiness)

    def contains(self, stage: Stage, name: str) -> bool:
        """Check for a registered ID without loading its implementation."""
        return name in self._stages[stage]

    @overload
    def resolve(self, stage: Literal["ingestor"], name: str) -> AudioIngestor: ...
    @overload
    def resolve(self, stage: Literal["separator"], name: str) -> StemSeparator: ...
    @overload
    def resolve(
        self, stage: Literal["pitch_transcriber"], name: str
    ) -> PitchTranscriber: ...
    @overload
    def resolve(
        self, stage: Literal["corroborator"], name: str
    ) -> NoteCorroborator: ...
    @overload
    def resolve(
        self, stage: Literal["fret_decoder"], name: str
    ) -> FretboardDecoder: ...
    @overload
    def resolve(
        self, stage: Literal["technique_classifier"], name: str
    ) -> TechniqueClassifier: ...
    @overload
    def resolve(self, stage: Literal["exporter"], name: str) -> ChartExporter: ...

    def resolve(self, stage: Stage, name: str) -> Component:
        """Instantiate the registered implementation and validate its interface."""
        entry = self._stages[stage].get(name)
        if entry is None:
            raise ValueError(f"Unknown {stage}: {name}")
        try:
            component = entry.factory()
        except Exception as exc:
            raise RuntimeError(f"Could not load {stage} {name!r}") from exc
        if not isinstance(component, _STAGE_TYPES[stage]):
            raise TypeError(f"{stage} {name!r} does not implement its stage protocol")
        return component

    def discover_entrypoints(
        self, group: str = "feedback_chart_generation.plugins"
    ) -> None:
        """Index entries named 'stage.id' and defer executing their factories."""
        for entry in entry_points(group=group):
            category, _, name = entry.name.partition(".")
            stage = next((item for item in _STAGE_TYPES if item == category), None)
            if stage is None or not name:
                logger.warning("Ignoring invalid pipeline plugin name %r", entry.name)
                continue
            if self.contains(stage, name):
                logger.warning("Ignoring duplicate pipeline plugin %r", entry.name)
                continue

            def factory(plugin: Any = entry) -> Component:
                implementation: Component = plugin.load()()
                return implementation

            self._register(stage, name, factory, "Installed entry-point plugin", None)

    def describe_capabilities(self) -> dict[str, list[dict[str, Any]]]:
        """List backends and optional local readiness without loading factories."""
        result: dict[str, list[dict[str, Any]]] = {}
        for stage, entries in self._stages.items():
            capabilities: list[dict[str, Any]] = []
            for name, entry in entries.items():
                available = None
                if entry.readiness is not None:
                    try:
                        available = entry.readiness()
                    except (ImportError, OSError, ValueError):
                        available = False
                capabilities.append(
                    {
                        "id": name,
                        "description": entry.description,
                        "available": available,
                    }
                )
            result[stage] = capabilities
        return result


_default: PipelineRegistry | None = None
_selection: ContextVar[tuple[PipelineConfig, PipelineRegistry] | None] = ContextVar(
    "chart_pipeline_selection", default=None
)


def default_registry() -> PipelineRegistry:
    """Return the shared lightweight registry with built-ins and installed plugins."""
    global _default
    if _default is None:
        from src.pipeline.builtin_plugins import register_builtins

        registry = PipelineRegistry()
        register_builtins(registry)
        registry.discover_entrypoints()
        _default = registry
    return _default


def current_pipeline() -> tuple[PipelineConfig, PipelineRegistry]:
    """Resolve settings for the current chart or use the specialist defaults."""
    selected = _selection.get()
    return selected if selected is not None else (PipelineConfig(), default_registry())


@contextmanager
def use_pipeline(
    config: PipelineConfig, registry: PipelineRegistry | None = None
) -> Iterator[None]:
    """Scope plugin settings to one chart call without changing its signature."""
    token = _selection.set(
        (config, registry if registry is not None else default_registry())
    )
    try:
        yield
    finally:
        _selection.reset(token)
