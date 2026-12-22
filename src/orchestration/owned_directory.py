"""Preserve temporary storage when native-process termination is uncertain."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import shutil
import tempfile
from pathlib import Path

from src.orchestration.windows_command import (
    CommandCleanupIncomplete,
    require_native_admission,
)


def cleanup_is_uncertain(error: BaseException) -> bool:
    """Recognize ownership failure through exception wrappers and groups."""
    pending = [error]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in visited:
            continue
        visited.add(id(current))
        if isinstance(current, CommandCleanupIncomplete):
            return True
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
    return False


@contextmanager
def owned_directory(
    *, prefix: str = "owned-pipeline-", parent: Path | None = None
) -> Iterator[str]:
    """Delete ordinary temporary work only after native ownership is resolved."""
    require_native_admission()
    directory = tempfile.mkdtemp(prefix=prefix, dir=parent)
    clean = True
    try:
        yield directory
    except BaseException as error:
        if cleanup_is_uncertain(error):
            clean = False
            error.add_note(
                f"Native cleanup is uncertain; staging retained at {directory}"
            )
        raise
    finally:
        if clean:
            shutil.rmtree(directory)
