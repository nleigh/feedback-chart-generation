from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.training.evidence_mode import require_simulation_opt_in
from src.training.run_manifest import RunManifest


class TestGemmaTrainingAdmission:
    """Exercise both CLI routes without permitting false production artifacts."""

    @pytest.mark.parametrize("entrypoint", ["train_gemma", "train_gemma_qlora"])
    @pytest.mark.parametrize("mode", ["standard", "smoke", "sweep", "real_override"])
    def test_rejection_preserves_existing_outputs(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        entrypoint: str,
        mode: str,
    ) -> None:
        dataset = tmp_path / "dataset.json"
        dataset.write_text("{}", encoding="utf-8")
        output = tmp_path / "output"
        output.mkdir()
        sentinel = output / "run_manifest.json"
        sentinel.write_bytes(b"existing evidence must remain unchanged")
        args = [entrypoint, "--output", str(output)]
        if mode == "standard":
            args += ["--dataset", str(dataset), "--model", str(tmp_path)]
        elif mode == "real_override":
            args += ["--simulate", "--smoke", "--require-real-evidence"]
        else:
            args += [f"--{mode}"]
        monkeypatch.setattr(sys, "argv", args)
        module = importlib.import_module(f"scripts.{entrypoint}")
        with pytest.raises(SystemExit) as error:
            module.main()
        assert error.value.code == 2
        assert list(output.iterdir()) == [sentinel]
        assert sentinel.read_bytes() == b"existing evidence must remain unchanged"

    @pytest.mark.parametrize("entrypoint", ["train_gemma", "train_gemma_qlora"])
    def test_simulation_is_incompatible_with_run_manifest(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        entrypoint: str,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                entrypoint,
                "--simulate",
                "--smoke",
                "--max-steps",
                "1",
                "--output",
                str(tmp_path),
            ],
        )
        importlib.import_module(f"scripts.{entrypoint}").main()
        report = json.loads(capsys.readouterr().out)
        assert report["production_eligible"] is False
        assert report["decision"] == "NOT_EVALUATED"
        assert report["device"] == "cpu"
        with pytest.raises(ValidationError):
            RunManifest.model_validate(report)
        assert [p.name for p in tmp_path.rglob("*") if p.is_file()] == [
            "unqualified_training.json"
        ]

    @pytest.mark.parametrize("flag", [1, "true", None])
    def test_opt_in_requires_boolean(self, flag: object) -> None:
        with pytest.raises(ValueError, match="boolean"):
            require_simulation_opt_in(simulate=flag, require_real_evidence=False)
