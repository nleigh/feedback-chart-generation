from __future__ import annotations

import multiprocessing
import os
import zipfile
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from tests.package_fixtures import write_package

from src.packaging import publication
from src.packaging.zipper import atomic_zip_archive, create_feedpak


def _exit_during_delivery(source: Path, target: Path, published: bool) -> None:
    def partial_copy(src: Path, stage: Path) -> None:
        stage.write_bytes(src.read_bytes()[:4])
        os._exit(71)

    publish = publication.publish_new

    def exit_after_publish(stage: Path, destination: Path) -> None:
        publish(stage, destination)
        os._exit(72)

    if published:
        with patch.object(publication, "publish_new", exit_after_publish):
            publication.publish_feedpak(source, target)
    else:
        with patch.object(publication.shutil, "copyfile", partial_copy):
            publication.publish_feedpak(source, target)


@pytest.mark.parametrize("published", [False, True])
def test_delivery_recovers_after_abrupt_worker_exit(
    tmp_path: Path, published: bool
) -> None:
    """Retry both sides of publication without exposing a partial or replacing a copy."""
    source = tmp_path / "trial.feedpak"
    source.write_bytes(b"verified fixture")
    library = tmp_path / "library"
    library.mkdir()
    target = library / source.name
    worker = multiprocessing.get_context("spawn").Process(
        target=_exit_during_delivery, args=(source, target, published)
    )
    worker.start()
    worker.join(timeout=30)
    if worker.is_alive():
        worker.terminate()
        worker.join(timeout=10)
    assert worker.exitcode == (72 if published else 71)
    assert target.exists() == published
    if not published:
        assert any(path.read_bytes() == b"veri" for path in library.iterdir())
    else:
        assert target.read_bytes() == source.read_bytes()
    inode = target.stat().st_ino if published else None
    for _ in range(2):
        assert publication.publish_feedpak(source, target) == target
        assert list(library.glob("*.feedpak")) == [target]
        assert target.read_bytes() == source.read_bytes()
        if inode is not None:
            assert target.stat().st_ino == inode
        inode = target.stat().st_ino


class TestAtomicPublication:
    def test_abrupt_writer_exit_preserves_old_archive_and_retry_is_isolated(
        self, tmp_path
    ):
        output = tmp_path / "song.feedpak"
        write_package(output, "Previous")
        previous = output.read_bytes()
        script = """
import os, sys
from src.packaging.zipper import atomic_zip_archive
with atomic_zip_archive(sys.argv[1]) as archive:
    archive.writestr('manifest.yaml', 'title: Interrupted')
    os._exit(7)
"""
        completed = subprocess.run(
            [sys.executable, "-c", script, str(output)],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert completed.returncode == 7, completed.stderr
        assert output.read_bytes() == previous
        abandoned = list(tmp_path.glob(".song.feedpak.*.tmp"))
        assert len(abandoned) == 1
        write_package(output, "Retry")
        assert abandoned[0].exists()
        with zipfile.ZipFile(output) as archive:
            assert b"title: Retry" in archive.read("manifest.yaml")

    @pytest.mark.parametrize("existing", [False, True])
    def test_write_failure_preserves_destination_and_cleans_temporary(
        self, tmp_path: Path, existing: bool
    ) -> None:
        output = tmp_path / "song.feedpak"
        if existing:
            output.write_bytes(b"previous artifact")
        stem = tmp_path / "stem.wav"
        stem.write_bytes(b"audio fixture")
        original_write = zipfile.ZipFile.write

        def fail_last(archive, source, arcname=None, **kwargs):
            if arcname == "stems/last.wav":
                raise OSError("injected final stem read failure")
            if existing:
                assert output.read_bytes() == b"previous artifact"
            else:
                assert not output.exists()
            return original_write(archive, source, arcname, **kwargs)

        with patch.object(zipfile.ZipFile, "write", fail_last):
            with pytest.raises(OSError, match="final stem"):
                create_feedpak(
                    str(output),
                    "title: Song",
                    {},
                    {"stems/first.wav": str(stem), "stems/last.wav": str(stem)},
                )
        assert (
            output.read_bytes() == b"previous artifact"
            if existing
            else not output.exists()
        )
        assert list(tmp_path.glob(".song.feedpak.*.tmp")) == []
        write_package(output, "Retry")
        with zipfile.ZipFile(output) as archive:
            assert archive.testzip() is None
            assert archive.read("stems/guitar.wav").startswith(b"RIFF")

    @pytest.mark.parametrize(
        "json_files,stem_files",
        [
            ({"arrangements/a.json": "{}", "arrangements/./a.json": "{}"}, {}),
            ({"MANIFEST.yaml": "{}"}, {}),
            ({"manifest.json": "{}"}, {}),
            ({"stems/guitar.wav": "{}"}, {"stems/guitar.wav": "unused"}),
            ({"stems": "{}"}, {"stems/guitar.wav": "unused"}),
            ({"notes\x00.json": "{}"}, {}),
        ],
    )
    def test_member_collisions_rejected_before_creating_output(
        self, tmp_path, json_files, stem_files
    ):
        output = tmp_path / "song.feedpak"
        with pytest.raises(ValueError):
            create_feedpak(str(output), "title: Song", json_files, stem_files)
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("failure", ["crc", "fsync", "replace"])
    def test_commit_failure_preserves_old_artifact(self, tmp_path, failure):
        output = tmp_path / "song.feedpak"
        output.write_bytes(b"previous artifact")
        target = {
            "crc": "zipfile.ZipFile.testzip",
            "fsync": "src.packaging.zipper.os.fsync",
            "replace": "src.packaging.zipper.os.replace",
        }[failure]
        with patch(target) as operation:
            if failure == "crc":
                operation.return_value = "manifest.yaml"
            else:
                operation.side_effect = OSError("injected commit failure")
            with pytest.raises((ValueError, OSError)):
                write_package(output, "New")
        assert output.read_bytes() == b"previous artifact"
        assert list(tmp_path.glob(".song.feedpak.*.tmp")) == []

    def test_shared_writer_rejects_duplicate_members(self, tmp_path):
        output = tmp_path / "song.feedpak"
        with pytest.raises(ValueError, match="Duplicate"):
            with atomic_zip_archive(str(output)) as archive:
                archive.writestr("arrangements/lead.json", "{}")
                archive.writestr("arrangements/LEAD.json", "{}")
        assert not output.exists()

    def test_missing_last_stem_does_not_truncate_previous_artifact(self, tmp_path):
        output = tmp_path / "song.feedpak"
        output.write_bytes(b"previous artifact")
        with pytest.raises(FileNotFoundError):
            create_feedpak(
                str(output), "title: Song", {}, {"stems/guitar.wav": "absent.wav"}
            )
        assert output.read_bytes() == b"previous artifact"
        assert list(tmp_path.glob(".song.feedpak.*.tmp")) == []
