"""Tests for centralized portable configuration and environment resolvers."""

from __future__ import annotations

from pathlib import Path

import pytest

import src.config as config


class TestConfigResolvers:
    """Verify environment overrides and portable cache fallbacks."""

    def test_models_dir_prefers_explicit_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        custom = tmp_path / "custom_models"
        custom.mkdir()
        monkeypatch.setenv("MODELS_DIR", str(custom))
        monkeypatch.delenv("RS_MODELS_DIR", raising=False)
        assert config.resolve_models_dir() == custom
        search = config.resolve_model_search_dirs("yourmt3")
        assert search[0] == custom / "yourmt3"

    def test_rs_models_dir_takes_priority(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        container_dir = tmp_path / "container_models"
        monkeypatch.setenv("RS_MODELS_DIR", str(container_dir))
        monkeypatch.setenv("MODELS_DIR", str(tmp_path / "other"))
        assert config.resolve_models_dir() == container_dir

    def test_portable_fallback_when_no_local_drives_exist(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("RS_MODELS_DIR", raising=False)
        monkeypatch.delenv("MODELS_DIR", raising=False)
        monkeypatch.setattr(config, "_DOTENV_CACHE", {})
        monkeypatch.setattr(config, "_WINDOWS_CONVENTIONAL_DRIVES", ("Z",))
        monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))

        resolved = config.resolve_models_dir()
        assert "feedback-chart-generation" in str(resolved)
        assert resolved.name == "models"
