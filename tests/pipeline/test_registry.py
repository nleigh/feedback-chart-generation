"""Exercise lazy model discovery and typed stage boundaries."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from src.pipeline import registry as registry_module
from src.pipeline.contracts import (
    ExportArtifact,
    NoteEvent,
    PipelineConfig,
    RefinedArrangementBundle,
    StemBundle,
    TranscriptionDraft,
)
from src.pipeline.registry import PipelineRegistry


class DummyPitch:
    name = "dummy"

    def transcribe(
        self, stems: StemBundle, work_dir: Path, config: PipelineConfig
    ) -> TranscriptionDraft:
        return TranscriptionDraft((NoteEvent(0.5, 0.25, 45, 1, 0),))


class DummyExporter:
    name = "dummy"

    def export(
        self, bundle: RefinedArrangementBundle, output_dir: Path, config: PipelineConfig
    ) -> ExportArtifact:
        path = output_dir / "fixture.dummy"
        path.write_text(json.dumps(bundle.arrangements), encoding="utf-8")
        return ExportArtifact(self.name, path)


def test_registry_factories_are_lazy_and_isolated() -> None:
    registry = PipelineRegistry()
    create_pitch = Mock(side_effect=DummyPitch)
    create_exporter = Mock(side_effect=DummyExporter)
    registry.register_pitch_transcriber("dummy", create_pitch, readiness=lambda: True)
    registry.register_exporter("dummy", create_exporter)
    assert registry.describe_capabilities()["pitch_transcriber"][0]["available"] is True
    create_pitch.assert_not_called()
    create_exporter.assert_not_called()
    assert isinstance(registry.resolve("pitch_transcriber", "dummy"), DummyPitch)
    assert isinstance(registry.resolve("exporter", "dummy"), DummyExporter)
    with pytest.raises(ValueError, match="Unknown exporter"):
        PipelineRegistry().resolve("exporter", "dummy")


def test_entrypoints_defer_import_and_isolate_bad_plugins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    valid = Mock()
    valid.name = "pitch_transcriber.installed"
    valid.load.return_value = DummyPitch
    broken = Mock()
    broken.name = "pitch_transcriber.broken"
    broken.load.side_effect = ImportError("runtime missing")
    malformed = Mock()
    malformed.name = "bad-category.example"
    monkeypatch.setattr(
        registry_module, "entry_points", lambda **_: [valid, broken, malformed]
    )

    registry = PipelineRegistry()
    registry.discover_entrypoints()
    assert len(registry.describe_capabilities()["pitch_transcriber"]) == 2
    valid.load.assert_not_called()
    broken.load.assert_not_called()
    with pytest.raises(RuntimeError, match="broken"):
        registry.resolve("pitch_transcriber", "broken")
    assert isinstance(registry.resolve("pitch_transcriber", "installed"), DummyPitch)
    malformed.load.assert_not_called()


def test_catalog_and_list_models_leave_ml_runtimes_unloaded() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from src.pipeline import contracts, registry; "
            "from src.cli import main; main(['list-models', '--json']); "
            "assert {'torch', 'demucs', 'librosa'}.isdisjoint(sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    models = json.loads(proc.stdout)
    assert any(item["id"] == "tart" for item in models["pitch_transcriber"])
    assert any(item["id"] == "gp5" for item in models["exporter"])
