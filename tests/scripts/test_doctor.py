"""Tests for environment diagnostic doctor script."""

from __future__ import annotations


import sys
import json
from pathlib import Path
import subprocess

import pytest

from scripts.doctor import inspect_project
from src.utils import doctor


class TestDoctor:
    """Validate diagnostics output structure and tool reporting."""

    def test_direct_script_from_outside_checkout(self, tmp_path):
        script = Path(__file__).resolve().parents[2] / "scripts/doctor.py"
        result = subprocess.run(
            [sys.executable, "-I", str(script)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        report = json.loads(result.stdout)
        assert isinstance(report["python_supported"], bool)

    def test_inspect_project_structure(self) -> None:
        report = inspect_project()
        assert "python" in report
        assert "python_supported" in report
        assert "modules" in report
        assert "tools" in report
        assert "checkpoint" in report
        assert "ai_models" in report

        assert report["python_supported"] == (sys.version_info[:2] == (3, 11))
        assert report["modules"]["fastapi"] is True
        assert report["modules"]["pydantic"] is True

    def test_override_with_wrong_digest_fails_preflight(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        checkpoint = tmp_path / "kong.pth"
        checkpoint.write_bytes(b"not the expected checkpoint")
        config = Path(__file__).resolve().parents[2] / "configs/first_chart.yaml"
        with pytest.raises(SystemExit) as failure:
            doctor.main(
                [
                    "--pipeline-config",
                    str(config),
                    "--stage1-ckpt",
                    str(checkpoint),
                    "--stage1-sha256",
                    "0" * 64,
                ]
            )
        assert failure.value.code == 1
        preflight = json.loads(capsys.readouterr().out)["preflight"]
        assert preflight["stage1_sha256_verified"] is False
        assert any("SHA-256 mismatch" in problem for problem in preflight["missing"])
        assert "kong_stage1" in preflight["components"]

    def test_stem_fission_preset_checks_both_separators(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.audio import stem_fission_runner

        config = tmp_path / "selection.yaml"
        config.write_text("separator: stem_fission\n", encoding="utf-8")
        monkeypatch.setattr(doctor, "resolve_models_dir", lambda: tmp_path)
        monkeypatch.setattr(
            doctor, "separator_problems", lambda _: ["Missing SW config"]
        )
        monkeypatch.setattr(stem_fission_runner, "available", lambda: False)
        report = doctor.inspect_preset("default", config, None)
        assert "stem_fission" in report["components"]
        assert "bs_roformer" in report["components"]
        assert "Missing SW config" in report["missing"]
        assert any("STEM_FISSION_PYTHON" in issue for issue in report["missing"])
        assert report["ready"] is False

        config.write_text("separator: none\n", encoding="utf-8")
        report = doctor.inspect_preset("default", config, None)
        assert not any("STEM_FISSION_PYTHON" in issue for issue in report["missing"])
