from __future__ import annotations

import os
import stat
import time
from pathlib import Path


def require_fresh_destination(destination: Path) -> None:
    """Reject existing outputs and linked or non-directory ancestors."""
    for ancestor in (destination, *destination.parents):
        try:
            attributes = ancestor.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(attributes.st_mode) or getattr(
            attributes, "st_file_attributes", 0
        ) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
            raise ValueError("Publication destination contains a link or reparse point")
        if ancestor == destination:
            raise FileExistsError(
                f"Publication destination already exists: {destination}"
            )
        if not stat.S_ISDIR(attributes.st_mode):
            raise NotADirectoryError(
                f"Publication parent is not a directory: {ancestor}"
            )


def _publish_windows_directory(staged: Path, destination: Path) -> None:
    """Retry brief Windows access/sharing failures without replacing a destination."""
    for attempt in range(5):
        require_fresh_destination(destination)
        try:
            os.rename(staged, destination)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))


def publish_directory(staged: Path, destination: Path) -> None:
    """Publish a caller-owned complete staging directory without replacing output."""
    require_fresh_destination(destination)
    if os.name == "nt":
        _publish_windows_directory(staged, destination)
        return

    import ctypes
    import sys

    if sys.platform != "linux":
        raise RuntimeError("Atomic directory publication requires Windows or Linux")
    library = ctypes.CDLL(None, use_errno=True)
    rename = getattr(library, "renameat2", None)
    if rename is None:
        raise RuntimeError("Atomic directory publication requires renameat2 support")
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    at_fdcwd = -100
    rename_noreplace = 1
    if (
        rename(
            at_fdcwd,
            os.fsencode(staged),
            at_fdcwd,
            os.fsencode(destination),
            rename_noreplace,
        )
        != 0
    ):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))
