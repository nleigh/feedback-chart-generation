"""Tests for unified `feedback-chart-generation` CLI subcommands and compatibility."""

from __future__ import annotations

import json
from pathlib import Path
import wave

import pytest
import yaml

from src.cli import main as cli_main
from src.packaging.zipper import create_feedpak


class TestUnifiedCLISubcommands:
    """Verify doctor, validate, and legacy flag-based invocations."""

    def test_doctor_subcommand_outputs_json(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cli_main(["doctor"])
        captured = capsys.readouterr()
        payload = json.loads(captured.out)
        assert "python" in payload
        assert "ai_models" in payload
        assert "tools" in payload

    def test_validate_subcommand_accepts_valid_and_rejects_missing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        stem = tmp_path / "guitar.wav"
        with wave.open(str(stem), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(8000)
            audio.writeframes(b"\x00\x10\x00\xf0" * 4000)
        manifest = {
            "format_version": "2.0",
            "title": "CLI Test",
            "artist": "Test Artist",
            "duration": 1.0,
            "arrangements": [
                {
                    "id": "lead",
                    "name": "Lead",
                    "type": "lead",
                    "file": "arrangements/lead.json",
                    "tuning": [0] * 6,
                    "capo": 0,
                }
            ],
            "stems": [{"id": "guitar", "file": "stems/guitar.wav"}],
        }
        archive = tmp_path / "valid.feedpak"
        create_feedpak(
            str(archive),
            yaml.safe_dump(manifest),
            {"arrangements/lead.json": json.dumps({"notes": []})},
            {"stems/guitar.wav": str(stem)},
        )
        cli_main(["validate", str(archive)])
        out = capsys.readouterr().out
        assert "[VALID]" in out

        with pytest.raises(SystemExit) as exc:
            cli_main(["validate", str(tmp_path / "nonexistent.feedpak")])
        assert exc.value.code == 1
