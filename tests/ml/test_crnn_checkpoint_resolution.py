from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ml.crnn_transcriber import resolve_default_crnn_checkpoint


def _write_manifest(
    directory: Path,
    selected: str,
    ranked: list[dict[str, object]] | None = None,
) -> None:
    payload: dict[str, object] = {"selected_checkpoint": selected}
    if ranked is not None:
        payload["ranked_candidates"] = ranked
    (directory / "selected_checkpoint.json").write_text(json.dumps(payload))


class TestResolveDefaultCrnnCheckpoint:
    def test_invalid_environment_does_not_select_another_model(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        (tmp_path / "crnn_baseline.pt").write_bytes(b"other weights")
        monkeypatch.setenv("CRNN_CHECKPOINT_PATH", str(tmp_path / "missing.pt"))
        with pytest.raises(FileNotFoundError, match="Configured CRNN checkpoint"):
            resolve_default_crnn_checkpoint(tmp_path)

    def test_env_path_wins(self, tmp_path: Path, monkeypatch) -> None:
        ckpt = tmp_path / "custom.pt"
        ckpt.write_bytes(b"fake")
        monkeypatch.setenv("CRNN_CHECKPOINT_PATH", str(ckpt))
        assert resolve_default_crnn_checkpoint(tmp_path) == str(ckpt)

    def test_manifest_selected_existing(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("CRNN_CHECKPOINT_PATH", raising=False)
        ckpt = tmp_path / "model.ckpt"
        ckpt.write_bytes(b"fake")
        _write_manifest(tmp_path, str(ckpt))
        assert resolve_default_crnn_checkpoint(tmp_path) == str(ckpt.resolve())

    def test_stale_selected_falls_back_to_qualified_ranked(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.delenv("CRNN_CHECKPOINT_PATH", raising=False)
        good = tmp_path / "epoch18.ckpt"
        good.write_bytes(b"fake")
        _write_manifest(
            tmp_path,
            str(tmp_path / "missing-epoch13.ckpt"),
            ranked=[
                {"path": str(tmp_path / "missing-epoch13.ckpt"), "qualified": True},
                {"path": str(good), "qualified": True},
            ],
        )
        assert resolve_default_crnn_checkpoint(tmp_path) == str(good.resolve())

    def test_baseline_fallback_without_manifest(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.delenv("CRNN_CHECKPOINT_PATH", raising=False)
        baseline = tmp_path / "crnn_baseline.pt"
        baseline.write_bytes(b"fake")
        assert resolve_default_crnn_checkpoint(tmp_path) == str(baseline.resolve())

    def test_none_when_nothing_found(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("CRNN_CHECKPOINT_PATH", raising=False)
        empty_models = tmp_path / "models"
        empty_models.mkdir()
        monkeypatch.setenv("MODELS_DIR", str(empty_models))
        assert resolve_default_crnn_checkpoint(tmp_path) is None
