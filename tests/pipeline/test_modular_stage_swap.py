"""Run the specialist entry point with isolated registered plugins."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock
import wave

import pytest

from src.pipeline import song_workflow
from src.pipeline.builtin_plugins import register_builtins
from src.pipeline.contracts import PipelineConfig
from src.pipeline.registry import PipelineRegistry, use_pipeline
from src.pipeline.stages import qa_review, transcription
from tests.pipeline.test_registry import DummyExporter, DummyPitch


def test_registered_pitch_and_exporter_run_in_chart_song(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "song.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((2, 2, 44100, 0, "NONE", ""))
        audio.writeframes(b"\x00" * (44100 * 2 * 2 * 2))
    work = tmp_path / "work"
    work.mkdir()
    (work / "candidates.json").write_text(
        '{"estimated_bpm": 120, "notes": []}', encoding="utf-8"
    )
    monkeypatch.setattr(song_workflow, "CrossProcessGPULock", Mock())
    monkeypatch.setattr(qa_review, "render_two_lane_review_sheet", lambda *_, **__: [])
    monkeypatch.setattr(
        transcription,
        "detect_tuning_and_capo_from_audio",
        lambda *_, **__: {
            "open_midi": [40, 45, 50, 55, 59, 64],
            "tuning_offsets": [0] * 6,
            "tuning_name": "Standard",
        },
    )
    registry = PipelineRegistry()
    register_builtins(registry)
    registry.register_pitch_transcriber("dummy", DummyPitch)
    registry.register_exporter("dummy", DummyExporter)
    config = PipelineConfig(
        pitch_transcriber="dummy", corroborator="off", exporters=("dummy",)
    )
    stages: list[str] = []
    with use_pipeline(config, registry):
        report = song_workflow.chart_song(
            source,
            work_dir=work,
            output_dir=tmp_path / "out",
            title="Plugin fixture",
            artist="Fixture",
            use_demucs=False,
            looper_mode="off",
            qa_mode="none",
            progress_callback=stages.append,
        )

    artifact = Path(report["exports"]["dummy"])
    assert artifact.is_file()
    assert json.loads(artifact.read_text(encoding="utf-8"))[0]["role"] == "lead"
    assert report["stage1_backend"] == "dummy"
    assert report["feedpak"] is None and report["musicxml"] is None
    assert (
        json.loads((work / "chart_report.json").read_text(encoding="utf-8"))["exports"]
        == report["exports"]
    )
    assert stages == [
        "separation",
        "transcription",
        "refinement",
        "qa_start",
        "packaging_start",
    ]
