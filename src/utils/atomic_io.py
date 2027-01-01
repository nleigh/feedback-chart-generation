"""Atomic file publication helpers shared across pipeline, training, and packaging."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any


def publish_atomic(
    path: Path,
    writer: Callable[[Path], Any],
    *,
    commit_guard: AbstractContextManager[None] | None = None,
) -> Path:
    """Write via a unique sibling temp file and atomically replace ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, filename = tempfile.mkstemp(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp"
    )
    os.close(fd)
    temporary = Path(filename)
    try:
        writer(temporary)
        with commit_guard if commit_guard is not None else nullcontext():
            for delay in (0.01, 0.03, 0.09, 0.27, 0.0):
                try:
                    os.replace(temporary, path)
                    break
                except PermissionError as exc:
                    if not delay or getattr(exc, "winerror", None) not in {5, 32, 33}:
                        raise
                    time.sleep(delay)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def write_text_atomic(path: Path, text: str) -> Path:
    """Atomically publish UTF-8 text to ``path``."""
    return publish_atomic(
        path, lambda target: target.write_text(text, encoding="utf-8")
    )


def write_json_atomic(
    path: Path,
    payload: Any,
    *,
    indent: int = 2,
    allow_nan: bool = True,
    trailing_newline: bool = False,
) -> Path:
    """Atomically publish JSON to ``path`` through a unique sibling temp file."""
    body = json.dumps(payload, indent=indent, allow_nan=allow_nan)
    if trailing_newline:
        body += "\n"
    return write_text_atomic(path, body)
