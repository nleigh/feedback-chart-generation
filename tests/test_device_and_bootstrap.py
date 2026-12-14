"""Tests for setup-models bootstrap CLI and cross-hardware device profiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.cli import main as cli_main
from src.utils.device import (
    recommended_inference_profile,
    release_accelerator_cache,
    select_vram_tier,
)
from src.utils.model_bootstrap import MODEL_SPECS, download_model_file, inspect_models


class TestModelBootstrap:
    """Verify checkpoint inspection, SHA verification, and CLI exit codes."""

    def test_inspect_models_reports_missing_core_in_empty_dir(
        self, tmp_path: Path
    ) -> None:
        report = inspect_models(tmp_path)
        assert report["core_ready"] is False
        assert "bs_roformer_sw" in report["missing_core"]

        with pytest.raises(SystemExit) as exc:
            cli_main(["setup-models", "--models-dir", str(tmp_path), "--verify"])
        assert exc.value.code == 2

    def test_inspect_models_passes_when_core_files_present(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        for spec in MODEL_SPECS:
            if spec.profile == "core":
                p = tmp_path / spec.rel_path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"weights")
        lock = tmp_path / "model-lock.json"
        lock.write_text(
            json.dumps(
                {
                    "version": 1,
                    "repo": "test/fixtures",
                    "revision": "1" * 40,
                    "sha256": {
                        spec.id: hashlib.sha256(b"weights").hexdigest()
                        for spec in MODEL_SPECS
                        if spec.profile == "core"
                    },
                }
            ),
            encoding="utf-8",
        )
        argv = [
            "setup-models",
            "--models-dir",
            str(tmp_path),
            "--verify",
            "--lock",
            str(lock),
        ]
        cli_main(argv)
        payload = json.loads(capsys.readouterr().out)
        assert payload["core_ready"] is True
        assert payload["missing_core"] == []
        spec = next(spec for spec in MODEL_SPECS if spec.profile == "core")
        (tmp_path / spec.rel_path).write_bytes(b"changed")
        with pytest.raises(SystemExit) as exc:
            cli_main(argv)
        assert exc.value.code == 1

    def test_download_model_file_enforces_sha256(self, tmp_path: Path) -> None:
        data = b"verified-checkpoint-bytes"
        good_sha = hashlib.sha256(data).hexdigest()

        class _Resp:
            def __init__(self, blob: bytes) -> None:
                self._buf = blob
                self._pos = 0

            def read(self, n: int) -> bytes:
                chunk = self._buf[self._pos : self._pos + n]
                self._pos += len(chunk)
                return chunk

            def __enter__(self) -> _Resp:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        dest = tmp_path / "model.bin"
        with patch(
            "src.utils.model_bootstrap.url_request.urlopen", return_value=_Resp(data)
        ):
            download_model_file(
                "https://example.invalid/m.bin", dest, expected_sha256=good_sha
            )
        assert dest.read_bytes() == data

        bad_dest = tmp_path / "bad.bin"
        with patch(
            "src.utils.model_bootstrap.url_request.urlopen", return_value=_Resp(data)
        ):
            with pytest.raises(ValueError, match="SHA-256 mismatch"):
                download_model_file(
                    "https://example.invalid/m.bin",
                    bad_dest,
                    expected_sha256="0" * 64,
                )
        assert not bad_dest.exists()

    def test_cli_download_uses_locked_revision_and_digest(self, tmp_path: Path) -> None:
        lock = tmp_path / "model-lock.json"
        revision = "1" * 40
        digest = "2" * 64
        lock.write_text(
            json.dumps(
                {
                    "version": 1,
                    "repo": "test/fixtures",
                    "revision": revision,
                    "sha256": {"beat_this": digest},
                }
            ),
            encoding="utf-8",
        )
        with patch("src.utils.model_bootstrap.download_model_file") as download:
            cli_main(
                [
                    "setup-models",
                    "--models-dir",
                    str(tmp_path),
                    "--lock",
                    str(lock),
                    "--hf-repo",
                    "test/fixtures",
                    "--profile",
                    "optional",
                ]
            )
        download.assert_called_once_with(
            f"https://huggingface.co/test/fixtures/resolve/{revision}/beat-this/beat_this-final0.ckpt",
            tmp_path / "beat-this/beat_this-final0.ckpt",
            expected_sha256=digest,
        )


class TestDevicePortability:
    """Verify VRAM tiers and low-VRAM / MPS / CPU profiles."""

    def test_vram_tiers_and_profiles(self) -> None:
        assert select_vram_tier("cuda", free_gb=24.0) == "high"
        assert select_vram_tier("cuda", free_gb=10.0) == "medium"
        assert select_vram_tier("cuda", free_gb=5.5) == "low"
        assert select_vram_tier("mps") == "mps"
        assert select_vram_tier("cpu") == "cpu"

        low = recommended_inference_profile("cpu")
        assert low["device"] == "cpu"
        assert low["separator_batch_size"] == 1
        assert low["use_fp16"] is False
        release_accelerator_cache()
