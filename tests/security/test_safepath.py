from __future__ import annotations

import os
from pathlib import Path
import tempfile

import pytest

from src.security.safepath import safe_join


class TestSafeJoin:
    """Validation suite for the safe_join path traversal guard."""

    def test_returns_valid_absolute_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = safe_join(tmp, "song.wav")
            assert Path(result) == (Path(tmp) / "song.wav").resolve()
            assert os.path.isabs(result)

    def test_nested_safe_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = safe_join(tmp, "audio/lead/track1.wav")
            expected = (Path(tmp) / "audio" / "lead" / "track1.wav").resolve()
            assert Path(result) == expected

    def test_dotdot_escape_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ValueError, match="Path traversal detected"):
                safe_join(tmp, "../etc/passwd")

    def test_deep_traversal_escape_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ValueError, match="Path traversal detected"):
                safe_join(tmp, "foo/../../bar/baz")

    def test_absolute_path_escape_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ValueError, match="Path traversal detected"):
                safe_join(tmp, "/tmp/malicious")

    def test_double_dot_resolves_to_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = safe_join(tmp, "subdir/..")
            assert Path(result) == Path(tmp).resolve()

    def test_empty_name_returns_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = safe_join(tmp, "")
            assert Path(result) == Path(tmp).resolve()

    def test_complex_but_safe_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = safe_join(tmp, "data/charts/arrangements/lead_v1.json")
            expected = (
                Path(tmp) / "data" / "charts" / "arrangements" / "lead_v1.json"
            ).resolve()
            assert Path(result) == expected

    def test_backslash_traversal_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ValueError, match="Path traversal detected"):
                safe_join(tmp, "..\\..\\windows\\system32")

    @pytest.mark.skipif(
        os.name != "nt", reason="Windows-style absolute paths only detected on Windows"
    )
    def test_windows_absolute_path_escape_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with pytest.raises(ValueError, match="Path traversal detected"):
                safe_join(tmp, "C:\\Windows\\System32")
