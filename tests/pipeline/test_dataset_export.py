from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from src.pipeline.dataset_export import export_dataset_pipeline
from src.training.dataset_exporter import FEEDPAK_EXPORT_DISABLED


class TestPipelineDatasetExport:
    """The pipeline and executable must expose retired export as failure."""

    def test_pipeline_reports_disabled(self, tmp_path: Path) -> None:
        """No archive is advertised as a usable training export."""
        (tmp_path / "song.feedpak").write_text("invalid archive")
        output = tmp_path / "batch.h5"
        report = export_dataset_pipeline(tmp_path, output)
        assert report["status"] == "disabled"
        assert report["failed_count"] == 1
        assert report["total_exported"] == 0
        assert report["error"] == FEEDPAK_EXPORT_DISABLED
        assert not output.exists()

    @pytest.mark.parametrize("with_archive", [False, True])
    def test_cli_exits_unsuccessfully(self, tmp_path: Path, with_archive: bool) -> None:
        """Actual CLI exits nonzero, including an empty input directory."""
        if with_archive:
            (tmp_path / "song.feedpak").write_text("invalid archive")
        output = tmp_path / "batch.h5"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.pipeline.dataset_export",
                "--input_dir",
                str(tmp_path),
                "--output_h5",
                str(output),
            ],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 1
        assert FEEDPAK_EXPORT_DISABLED in result.stderr
        assert "Total Exported: 0" in result.stdout
        assert not output.exists()
