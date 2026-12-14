from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.audio.demucs_client import (
    DemucsServerError,
    separate_stems_remote,
)


class DummyStreamResponse:
    def __init__(self, content: bytes, status_code: int = 200) -> None:
        self.content = content
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_bytes(self, chunk_size: int = 65536):
        yield self.content

    def __enter__(self) -> DummyStreamResponse:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        pass


class TestDemucsClient:
    """Tests for the concrete remote separation protocol and trust boundaries."""

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            separate_stems_remote(
                "http://server", str(tmp_path / "missing"), str(tmp_path)
            )

    @patch("src.audio.demucs_client.httpx.Client")
    def test_uploads_and_downloads_stems(
        self, client_type: MagicMock, tmp_path: Path
    ) -> None:
        audio = tmp_path / "song.wav"
        audio.write_bytes(b"audio")
        client = client_type.return_value.__enter__.return_value
        post = client.post.return_value
        post.status_code = 200
        content = b"guitar audio"
        post.json.return_value = {
            "stems": {"guitar": "http://server/files/guitar.wav"},
            "sha256": {"guitar": hashlib.sha256(content).hexdigest()},
        }
        client.stream.return_value = DummyStreamResponse(content)

        stems = separate_stems_remote(
            "http://server", str(audio), str(tmp_path / "out")
        )

        assert Path(stems["guitar"]).read_bytes() == content
        client.post.assert_called_once()

    @patch("src.audio.demucs_client.httpx.Client")
    def test_completed_response_requires_stem_urls(
        self, client_type: MagicMock, tmp_path: Path
    ) -> None:
        audio = tmp_path / "song.wav"
        audio.write_bytes(b"audio")
        client = client_type.return_value.__enter__.return_value
        client.post.return_value.status_code = 200
        client.post.return_value.json.return_value = {"status": "completed"}

        with pytest.raises(DemucsServerError, match="stems map"):
            separate_stems_remote("http://server", str(audio), str(tmp_path / "out"))

    @patch("src.audio.demucs_client.httpx.Client")
    def test_origin_policy_enforcement(
        self, client_type: MagicMock, tmp_path: Path
    ) -> None:
        audio = tmp_path / "song.wav"
        audio.write_bytes(b"audio")
        client = client_type.return_value.__enter__.return_value
        client.post.return_value.status_code = 200
        client.post.return_value.json.return_value = {
            "stems": {"guitar": "http://evil-server.com/stems/guitar.wav"}
        }

        with pytest.raises(DemucsServerError, match="Download origin violation"):
            separate_stems_remote(
                "http://trusted-server.com:8000", str(audio), str(tmp_path / "out")
            )

    @patch("src.audio.demucs_client.httpx.Client")
    def test_path_traversal_stem_name_rejected(
        self, client_type: MagicMock, tmp_path: Path
    ) -> None:
        audio = tmp_path / "song.wav"
        audio.write_bytes(b"audio")
        client = client_type.return_value.__enter__.return_value
        client.post.return_value.status_code = 200
        client.post.return_value.json.return_value = {
            "stems": {"../../etc/passwd": "http://server/stems/guitar.wav"}
        }

        with pytest.raises(DemucsServerError, match="path traversal"):
            separate_stems_remote("http://server", str(audio), str(tmp_path / "out"))

    @patch("src.audio.demucs_client.httpx.Client")
    def test_max_size_limit_aborts_and_cleans_up(
        self, client_type: MagicMock, tmp_path: Path
    ) -> None:
        audio = tmp_path / "song.wav"
        audio.write_bytes(b"audio")
        client = client_type.return_value.__enter__.return_value
        client.post.return_value.status_code = 200
        client.post.return_value.json.return_value = {
            "stems": {"guitar": "http://server/guitar.wav"}
        }
        client.stream.return_value = DummyStreamResponse(b"A" * 200)

        out_dir = tmp_path / "out"
        with pytest.raises(DemucsServerError, match="exceeded maximum allowed size"):
            separate_stems_remote(
                "http://server",
                str(audio),
                str(out_dir),
                max_stem_bytes=100,
            )

        assert not any(out_dir.glob("*.tmp_*"))
        assert not (out_dir / "guitar.wav").exists()

    @patch("src.audio.demucs_client.httpx.Client")
    def test_checksum_mismatch_cleans_up(
        self, client_type: MagicMock, tmp_path: Path
    ) -> None:
        audio = tmp_path / "song.wav"
        audio.write_bytes(b"audio")
        client = client_type.return_value.__enter__.return_value
        client.post.return_value.status_code = 200
        client.post.return_value.json.return_value = {
            "stems": {"guitar": "http://server/guitar.wav"},
            "sha256": {"guitar": "invalid_hash"},
        }
        client.stream.return_value = DummyStreamResponse(b"audio data")

        out_dir = tmp_path / "out"
        with pytest.raises(DemucsServerError, match="Checksum mismatch"):
            separate_stems_remote("http://server", str(audio), str(out_dir))

        assert not (out_dir / "guitar.wav").exists()

    @patch("src.ml.demucs_runner.separate_stems")
    @patch("src.audio.demucs_client.httpx.Client")
    def test_fallback_local(
        self,
        client_type: MagicMock,
        local_separate: MagicMock,
        tmp_path: Path,
    ) -> None:
        audio = tmp_path / "song.wav"
        audio.write_bytes(b"audio")
        client_type.return_value.__enter__.side_effect = OSError("offline")
        local_separate.return_value = {"guitar": "local.wav"}

        result = separate_stems_remote(
            "http://server", str(audio), str(tmp_path), fallback_local=True
        )

        assert result == {"guitar": "local.wav"}
