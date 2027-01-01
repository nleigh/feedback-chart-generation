"""Exercise Windows sharing failures without relying on a file scanner."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.utils.atomic_io import publish_atomic


def _busy() -> PermissionError:
    error = PermissionError("Receipt briefly in use")
    setattr(error, "winerror", 5)
    return error


def test_retry_only_the_rename(tmp_path: Path) -> None:
    """Reuse the completed temporary file if the destination is briefly busy."""
    dest = tmp_path / "receipt.json"
    dest.write_bytes(b"old")
    replace = os.replace
    attempts = []
    writes = []

    def write(path: Path) -> None:
        writes.append(path)
        path.write_bytes(b"new")

    def rename(source: Path, target: Path) -> None:
        attempts.append(source)
        assert target.read_bytes() == b"old"
        if len(attempts) == 1:
            raise _busy()
        replace(source, target)

    with patch("src.utils.atomic_io.os.replace", side_effect=rename):
        publish_atomic(dest, write)
    assert attempts == writes * 2
    assert dest.read_bytes() == b"new"
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize("busy", [True, False])
def test_persistent_failure_preserves_previous(tmp_path: Path, busy: bool) -> None:
    """Propagate persistent errors and do not retry unrelated permissions."""
    dest = tmp_path / "receipt.json"
    dest.write_bytes(b"old")
    error = _busy() if busy else PermissionError("Denied")
    with (
        patch("src.utils.atomic_io.os.replace", side_effect=error) as replace,
        patch("src.utils.atomic_io.time.sleep"),
        pytest.raises(PermissionError),
    ):
        publish_atomic(dest, lambda path: path.write_bytes(b"new"))
    assert replace.call_count == (5 if busy else 1)
    assert dest.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [dest]
