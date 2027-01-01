"""Verify preset validation, precedence and child-process routing."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.pipeline import chart_song_cli, song_workflow
from src.pipeline.chart_long_audio_cli import build_chart_song_command
from src.pipeline.preset_loader import load_preset
from src.pipeline.registry import current_pipeline


def test_preset_overrides_and_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "selection.yaml"
    path.write_text('separator: none\nqa_mode: "local"\n', encoding="utf-8")
    plan = load_preset("low_vram", path, separator="roformer", exporters=("musicxml",))
    assert plan.pipeline_config().separator == "bs_roformer"
    assert plan.qa_mode == "local"
    assert plan.max_notes_per_chunk == 24
    assert plan.exporters == ("musicxml",)
    assert load_preset("full_band").exporters == ("feedpak", "musicxml", "gp5")
    path.write_text("unknown: true\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="Extra inputs"):
        load_preset("default", path)
    with pytest.raises(ValueError, match="Unknown exporter"):
        load_preset("default", exporters=("missing",)).pipeline_config()


def test_cli_explicit_flags_override_preset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = []

    def fake_chart(*_, **kwargs):
        config, _ = current_pipeline()
        seen.append((config, kwargs))
        return {}

    monkeypatch.setattr(song_workflow, "chart_song", fake_chart)
    checkpoint = tmp_path / "kong.pth"
    checkpoint.touch()
    chart_song_cli.main(
        [
            "a.wav",
            "--preset",
            "full_band",
            "--separator",
            "stem_fission",
            "--drums",
            "off",
            "--qa-mode",
            "frontier",
            "--exporters",
            "musicxml",
            "--stage1-backend",
            "kong_stage1",
            "--stage1-ckpt",
            str(checkpoint),
        ]
    )
    config, kwargs = seen[0]
    assert kwargs["drums_mode"] == "off"
    assert kwargs["piano_mode"] == "auto"
    assert kwargs["qa_mode"] == "frontier"
    assert config.exporters == ("musicxml",)
    assert config.pitch_transcriber == "kong_stage1"
    assert config.stage1_checkpoint == checkpoint
    assert config.separator == "stem_fission"


def test_long_cli_child_inherits_preset_without_injected_overrides(
    tmp_path: Path,
) -> None:
    config = tmp_path / "local.yaml"
    cmd = build_chart_song_command(
        Path("segment.wav"),
        part_work_dir=tmp_path,
        title="Track",
        artist="Artist",
        preset="fast",
        pipeline_config=config,
        exporters=("musicxml", "gp5"),
    )
    assert cmd[cmd.index("--pipeline-config") + 1] == str(config)
    assert cmd[cmd.index("--preset") + 1] == "fast"
    assert cmd[cmd.index("--exporters") + 1] == "musicxml,gp5"
    assert "--separator" not in cmd
    assert "--stage1-backend" not in cmd
