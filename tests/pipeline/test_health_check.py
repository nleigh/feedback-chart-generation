from __future__ import annotations

import json
from pathlib import Path
import zipfile

from tests.package_fixtures import package_members

from src.pipeline.health_check import (
    scan_dataset_health,
    verify_feedpak_archive,
)


class TestHealthCheck:
    """Test suite for dataset integrity and health check CLI functionality."""

    def test_verify_feedpak_archive_valid(self, tmp_path: Path) -> None:
        """Verify valid .feedpak zip file with manifest.yaml passes check."""
        feedpak_file = tmp_path / "song.feedpak"
        with zipfile.ZipFile(feedpak_file, "w") as zf:
            for name, data in package_members().items():
                zf.writestr(name, data)

        errors = verify_feedpak_archive(feedpak_file)
        assert len(errors) == 0

    def test_verify_feedpak_archive_missing_manifest(self, tmp_path: Path) -> None:
        """Verify archive missing manifest files is flagged as error."""
        no_manifest_file = tmp_path / "no_manifest.feedpak"
        with zipfile.ZipFile(no_manifest_file, "w") as zf:
            zf.writestr("lead.json", json.dumps([]))

        errors = verify_feedpak_archive(no_manifest_file)
        assert len(errors) == 1
        assert "Missing manifest file" in errors[0]

    def test_verify_feedpak_archive_invalid_ogg(self, tmp_path: Path) -> None:
        """Verify OGG audio with invalid magic header is flagged as error."""
        bad_ogg_file = tmp_path / "bad_ogg.feedpak"
        members = package_members()
        members["stems/guitar.wav"] = b"RIFF" + bytes(40)
        with zipfile.ZipFile(bad_ogg_file, "w") as zf:
            for name, data in members.items():
                zf.writestr(name, data)

        errors = verify_feedpak_archive(bad_ogg_file)
        assert len(errors) == 1
        assert "Invalid package" in errors[0]

    def test_scan_dataset_health(self, tmp_path: Path) -> None:
        """Verify scan_dataset_health scans directory recursively and compiles report."""
        valid_pak = tmp_path / "valid.feedpak"
        with zipfile.ZipFile(valid_pak, "w") as zf:
            for name, data in package_members().items():
                zf.writestr(name, data)

        corrupt_pak = tmp_path / "corrupt.feedpak"
        with open(corrupt_pak, "wb") as f:
            f.write(b"NOTAZIPFILE")

        report = scan_dataset_health(tmp_path)
        assert report["total_archives"] == 2
        assert report["valid_archives"] == 1
        assert report["corrupted_archives"] == 1
        assert len(report["reports"]) == 2
