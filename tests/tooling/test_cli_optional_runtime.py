from __future__ import annotations

import builtins
from typing import Any
from unittest.mock import patch

import pytest

from src.cli import main


class TestOptionalRuntime:
    """Distinguish absent optional dependencies from broken application imports."""

    @pytest.mark.parametrize("missing", ["httpx", "torch", "basic_pitch"])
    def test_missing_runtime_has_install_guidance(
        self, missing: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        original = builtins.__import__

        def importing(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "src.main":
                raise ModuleNotFoundError(f"No module named {missing}", name=missing)
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=importing):
            with pytest.raises(SystemExit) as result:
                main(["--audio", "song.wav", "--output_dir", "output"])
        assert result.value.code == 2
        error = capsys.readouterr().err
        assert missing in error
        assert "uv sync --locked --extra ml" in error
        assert "Traceback" not in error

    @pytest.mark.parametrize("missing", ["src.internal_missing", "torch.broken"])
    def test_broken_import_is_not_reported_as_missing_profile(
        self, missing: str
    ) -> None:
        original = builtins.__import__
        failure = ModuleNotFoundError("broken internal import", name=missing)

        def importing(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "src.main":
                raise failure
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=importing):
            with pytest.raises(ModuleNotFoundError) as result:
                main(["--audio", "song.wav", "--output_dir", "output"])
        assert result.value is failure

    def test_help_does_not_load_runtime(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        original = builtins.__import__

        def importing(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "src.main":
                pytest.fail("Help imported the pipeline runtime")
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=importing):
            with pytest.raises(SystemExit) as result:
                main(["--help"])
        assert result.value.code == 0
        assert "--audio" in capsys.readouterr().out
