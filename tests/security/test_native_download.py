from __future__ import annotations

import hashlib
import subprocess

import pytest

from src.security import native_download


class TestNativeDownload:
    """Exercise the actual owned download child with deterministic response streams."""

    @pytest.mark.parametrize("payload", [b"binary", b"short", b"too many bytes"])
    def test_response_size_and_hash(self, tmp_path, monkeypatch, payload):
        worker = (
            "import io, urllib.request\n"
            "class Opener:\n"
            f"    def open(self, *args, **kwargs): return io.BytesIO({payload!r})\n"
            "urllib.request.build_opener = lambda *args: Opener()\n"
        ) + native_download._WORKER
        monkeypatch.setattr(native_download, "_WORKER", worker)
        target = tmp_path / "archive"
        profile = {
            "url": "https://example.invalid/tool.zip",
            "archive_bytes": 6,
            "archive_sha256": hashlib.sha256(b"binary").hexdigest(),
        }
        if payload == b"binary":
            native_download.download_archive(profile, target)
            assert target.read_bytes() == payload
        else:
            with pytest.raises(RuntimeError):
                native_download.download_archive(profile, target)
            assert target.stat().st_size <= 6

    def test_timeout_reaps_child(self, tmp_path, monkeypatch):
        monkeypatch.setattr(native_download, "_WORKER", "import time; time.sleep(60)")
        original = subprocess.Popen
        children = []

        def spawn(*args, **kwargs):
            child = original(*args, **kwargs)
            children.append(child)
            return child

        monkeypatch.setattr(subprocess, "Popen", spawn)
        with pytest.raises(RuntimeError, match="deadline"):
            native_download.download_archive(
                {"url": "https://example.invalid/tool", "archive_bytes": 6},
                tmp_path / "archive",
                timeout=0.2,
            )
        assert len(children) == 1
        assert children[0].poll() is not None

    def test_wrong_hash_rejected_after_successful_child(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            native_download,
            "_WORKER",
            "import pathlib,sys; pathlib.Path(sys.argv[2]).write_bytes(b'binary')",
        )
        with pytest.raises(ValueError, match="hash"):
            native_download.download_archive(
                {
                    "url": "https://example.invalid/tool",
                    "archive_bytes": 6,
                    "archive_sha256": "0" * 64,
                },
                tmp_path / "archive",
            )

    def test_non_https_rejected(self, tmp_path):
        with pytest.raises(RuntimeError):
            native_download.download_archive(
                {"url": "http://example.invalid/tool", "archive_bytes": 6},
                tmp_path / "archive",
            )
        assert not (tmp_path / "archive").exists()
