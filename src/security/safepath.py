from __future__ import annotations

import os
from pathlib import Path
import re

WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "COM1",
    "COM2",
    "COM3",
    "COM4",
    "COM5",
    "COM6",
    "COM7",
    "COM8",
    "COM9",
    "LPT1",
    "LPT2",
    "LPT3",
    "LPT4",
    "LPT5",
    "LPT6",
    "LPT7",
    "LPT8",
    "LPT9",
}

CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x1f\x7f]")


def safe_join(root: str, name: str) -> str:
    """Safely join an untrusted filename to a root directory.

    Resolves the combined path and verifies it remains strictly inside *root*.
    Rejects path traversal (``..``), rooted paths, Windows device names,
    alternate data streams, null bytes, and control characters.

    Parameters
    ----------
    root:
        Trusted base directory (e.g. an extraction sandbox).
    name:
        Potentially untrusted path fragment originating from an
        archive entry name.

    Returns
    -------
    The absolute, normalised path guaranteed to reside under *root*.

    Raises
    ------
    ValueError
        When the resolved path escapes the root directory or contains
        hostile/forbidden path patterns.
    """
    if not isinstance(name, str) or not isinstance(root, str):
        raise ValueError("Path traversal detected: non-string arguments")

    if CONTROL_CHAR_PATTERN.search(name):
        raise ValueError("Path traversal detected: invalid control characters")

    # Reject alternate data streams (e.g. "file.xml:stream" or "::$DATA")
    if ":" in name and not (os.name == "nt" and re.match(r"^[a-zA-Z]:", name)):
        raise ValueError("Path traversal detected: alternate data stream")

    root_path = Path(root).resolve()

    # Treat backslashes as path separators to catch Windows-style traversal
    name_normalized = name.replace("\\", "/")

    # Check for rooted paths
    if (
        name_normalized.startswith("/")
        or name.startswith("\\")
        or re.match(r"^[a-zA-Z]:", name)
        or Path(name_normalized).is_absolute()
        or (os.name == "nt" and Path(name).is_absolute())
    ):
        raise ValueError("Path traversal detected: rooted path")

    # Check components for reserved device names or invalid tokens
    parts = [p for p in name_normalized.split("/") if p]
    for part in parts:
        trimmed = part.rstrip(" .")
        stem = trimmed.split(".")[0].rstrip(" ").upper()
        if (
            stem in WINDOWS_RESERVED_NAMES
            or trimmed.upper() in WINDOWS_RESERVED_NAMES
            or part.upper() in WINDOWS_RESERVED_NAMES
        ):
            raise ValueError(f"Path traversal detected: reserved device name {part}")
        if ":" in part:
            raise ValueError("Path traversal detected: alternate data stream")

    try:
        resolved_path = (root_path / name_normalized).resolve()

        if not resolved_path.is_relative_to(root_path):
            raise ValueError("Path traversal detected: escapes root")
        if os.path.commonpath([str(root_path), str(resolved_path)]) != str(root_path):
            raise ValueError("Path traversal detected: escapes root")
    except (ValueError, RuntimeError):
        raise ValueError("Path traversal detected") from None

    return str(resolved_path)
