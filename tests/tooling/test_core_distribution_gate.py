from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from scripts import check_core_distribution as gate


class TestCoreDistributionGate:
    """Reject failed subprocesses and unsupported qualification environments."""

    def test_failed_command_retains_log(self, tmp_path: Path) -> None:
        log = tmp_path / "failed.log"
        with pytest.raises(RuntimeError, match="Command failed \\(7\\)"):
            gate._run(
                [
                    sys.executable,
                    "-c",
                    "import sys; print('failure evidence'); sys.exit(7)",
                ],
                tmp_path,
                dict(os.environ),
                log,
            )
        assert "failure evidence" in log.read_text()

    def test_wrong_resolver_fails_before_creating_output(self, tmp_path: Path) -> None:
        output = tmp_path / "result"
        version = subprocess.CompletedProcess([], 0, stdout="uv 0.0.1\n")
        with patch.object(sys, "argv", ["gate", "--output", str(output)]), patch.object(
            gate.shutil, "which", return_value="uv"
        ), patch.object(gate.subprocess, "run", return_value=version):
            with pytest.raises(SystemExit) as result:
                gate.main()
        assert result.value.code == 2
        assert not output.exists()

    def test_existing_output_is_not_reused(self, tmp_path: Path) -> None:
        marker = tmp_path / "existing.txt"
        marker.write_text("preserve")
        version = subprocess.CompletedProcess([], 0, stdout="uv 0.11.17\n")
        with patch.object(
            sys, "argv", ["gate", "--output", str(tmp_path)]
        ), patch.object(gate.shutil, "which", return_value="uv"), patch.object(
            gate.subprocess, "run", return_value=version
        ), patch.object(gate, "_run") as run:
            with pytest.raises(FileExistsError):
                gate.main()
        run.assert_not_called()
        assert marker.read_text() == "preserve"

    def test_failed_build_cannot_publish_success(self, tmp_path: Path) -> None:
        output = tmp_path / "result"
        version = subprocess.CompletedProcess([], 0, stdout="uv 0.11.17\n")
        with patch.object(sys, "argv", ["gate", "--output", str(output)]), patch.object(
            gate.shutil, "which", return_value="uv"
        ), patch.object(gate.subprocess, "run", return_value=version), patch.object(
            gate, "_run", side_effect=RuntimeError("build failed")
        ):
            with pytest.raises(RuntimeError, match="build failed"):
                gate.main()
        assert not (output / "report.json").exists()
