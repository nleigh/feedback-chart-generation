"""Bounded retry preserves atomic publication and refuses competing outputs."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.security import atomic_directory as publication


def windows_error(code: int) -> OSError:
    """Construct a portable Windows error double."""
    error = OSError("publication unavailable")
    error.winerror = code
    return error


class TestWindowsPublicationRetry:
    """Exercise real staging alongside deterministic native failures."""

    @pytest.mark.parametrize("code", [5, 32])
    def test_transient_failure_retries_complete_staging(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
    ) -> None:
        staged, target = tmp_path / "payload", tmp_path / "output"
        staged.mkdir()
        (staged / "audio.wav").write_bytes(b"complete audio")
        calls: list[int] = []
        delays: list[float] = []

        def temporary_failure(source: Path, destination: Path) -> None:
            assert source == staged and destination == target
            assert not target.exists()
            assert (staged / "audio.wav").read_bytes() == b"complete audio"
            calls.append(1)
            if len(calls) < 3:
                raise windows_error(code)

        monkeypatch.setattr(publication.os, "rename", temporary_failure)
        monkeypatch.setattr(publication.time, "sleep", delays.append)
        publication._publish_windows_directory(staged, target)
        assert len(calls) == 3
        assert delays == pytest.approx([0.05, 0.1])
        assert staged.exists() and not target.exists()
        assert (staged / "audio.wav").read_bytes() == b"complete audio"

    def test_real_publication_preserves_complete_payload(self, tmp_path: Path) -> None:
        staged, target = tmp_path / "payload", tmp_path / "output"
        staged.mkdir()
        (staged / "audio.wav").write_bytes(b"complete audio")
        publication.publish_directory(staged, target)
        assert not staged.exists()
        assert (target / "audio.wav").read_bytes() == b"complete audio"

    @pytest.mark.parametrize("code,attempts", [(5, 5), (32, 5), (3, 1), (183, 1)])
    def test_persistent_or_unrelated_error_is_propagated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, attempts: int
    ) -> None:
        staged, target = tmp_path / "payload", tmp_path / "output"
        staged.mkdir()
        calls: list[int] = []
        delays: list[float] = []
        error = windows_error(code)

        def fail(source: Path, destination: Path) -> None:
            calls.append(1)
            raise error

        monkeypatch.setattr(publication.os, "rename", fail)
        monkeypatch.setattr(publication.time, "sleep", delays.append)
        with pytest.raises(OSError) as caught:
            publication._publish_windows_directory(staged, target)
        assert caught.value is error
        assert len(calls) == attempts
        assert delays == pytest.approx([0.05, 0.1, 0.15, 0.2] if attempts == 5 else [])
        assert staged.exists() and not target.exists()

    def test_competing_output_between_attempts_is_untouched(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        staged, target = tmp_path / "payload", tmp_path / "output"
        staged.mkdir()
        calls: list[int] = []

        def fail(source: Path, destination: Path) -> None:
            calls.append(1)
            raise windows_error(5)

        def competitor(delay: float) -> None:
            target.mkdir()
            (target / "sentinel").write_bytes(b"other publisher")

        monkeypatch.setattr(publication.os, "rename", fail)
        monkeypatch.setattr(publication.time, "sleep", competitor)
        with pytest.raises(FileExistsError):
            publication._publish_windows_directory(staged, target)
        assert calls == [1]
        assert (target / "sentinel").read_bytes() == b"other publisher"
        assert staged.exists()

    def test_parent_revalidated_before_retry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        staged, target = tmp_path / "payload", tmp_path / "output"
        staged.mkdir()
        checks: list[int] = []
        calls: list[int] = []

        def check(destination: Path) -> None:
            checks.append(1)
            if len(checks) == 2:
                raise ValueError("parent became a reparse point")

        def fail(source: Path, destination: Path) -> None:
            calls.append(1)
            raise windows_error(5)

        monkeypatch.setattr(publication, "require_fresh_destination", check)
        monkeypatch.setattr(publication.os, "rename", fail)
        monkeypatch.setattr(publication.time, "sleep", lambda delay: None)
        with pytest.raises(ValueError, match="reparse"):
            publication._publish_windows_directory(staged, target)
        assert checks == [1, 1] and calls == [1]
