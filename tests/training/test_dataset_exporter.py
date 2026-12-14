from __future__ import annotations

import json
from pathlib import Path
import zipfile

import h5py
import pytest

from src.training.dataset_exporter import (
    FEEDPAK_EXPORT_DISABLED,
    DatasetExporter,
)


class TestDatasetExporter:
    """Retired export must never publish fabricated features or replace data."""

    @pytest.mark.parametrize("with_chart", [False, True])
    def test_rejects_archive_without_creating_output(
        self, tmp_path: Path, with_chart: bool, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Previously accepted archives now fail explicitly without writing."""
        feedpak = tmp_path / "sample.feedpak"
        with zipfile.ZipFile(feedpak, "w") as archive:
            archive.writestr("manifest.yaml", "title: Test")
            if with_chart:
                archive.writestr(
                    "lead.json", json.dumps([{"time": 0.5, "string": 1, "fret": 3}])
                )
        original = feedpak.read_bytes()
        output = tmp_path / "new" / "dataset.h5"
        assert not DatasetExporter(output).export_feedpak_to_h5(feedpak)
        assert not output.parent.exists()
        assert feedpak.read_bytes() == original
        assert FEEDPAK_EXPORT_DISABLED in caplog.text

    def test_preserves_existing_hdf5(self, tmp_path: Path) -> None:
        """A repeated dataset name cannot delete or replace an existing entry."""
        output = tmp_path / "dataset.h5"
        with h5py.File(output, "w") as handle:
            handle.create_group("track_01").create_dataset("reviewed", data=[1, 2, 3])
        original = output.read_bytes()
        assert not DatasetExporter(output).export_feedpak_to_h5(
            tmp_path / "missing.feedpak", dataset_name="track_01", max_frames=100
        )
        assert output.read_bytes() == original

    def test_batch_counts_rejections(self, tmp_path: Path) -> None:
        """Even invalid nested archives are counted as failures, never successes."""
        (tmp_path / "nested").mkdir()
        (tmp_path / "one.feedpak").write_text("invalid archive")
        (tmp_path / "nested" / "two.feedpak").write_text("invalid archive")
        output = tmp_path / "out.h5"
        report = DatasetExporter(output).batch_export_directory(tmp_path)
        assert report == {
            "status": "disabled",
            "total_exported": 0,
            "failed_count": 2,
            "error": FEEDPAK_EXPORT_DISABLED,
        }
        assert not output.exists()

    @pytest.mark.parametrize("input_kind", ["empty", "missing", "file"])
    def test_unusable_input_never_reports_success(
        self, tmp_path: Path, input_kind: str
    ) -> None:
        """Empty and invalid input directories retain the disabled status."""
        source = tmp_path / "input"
        if input_kind == "empty":
            source.mkdir()
        elif input_kind == "file":
            source.write_text("not a directory")
        report = DatasetExporter(tmp_path / "out.h5").batch_export_directory(source)
        assert report["status"] == "disabled"
        assert report["total_exported"] == report["failed_count"] == 0
        assert report["error"] == FEEDPAK_EXPORT_DISABLED
        assert ("input_error" in report) == (input_kind != "empty")
