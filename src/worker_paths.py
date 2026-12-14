"""Source and installed locations of explicitly packaged chart workers."""

from __future__ import annotations

from pathlib import Path

WORKERS = (
    "scripts/tart_transcribe.py",
    "scripts/extract_vocal_melody.py",
    "skills/chart-guitar-passages/scripts/candidates.py",
)


def worker_path(relative: str) -> Path:
    """Resolve only bundled worker entry points."""
    if relative not in WORKERS:
        raise ValueError("Unknown chart worker")
    package = Path(__file__).resolve().parent
    installed = package / "workers" / Path(relative).name
    return installed if installed.is_file() else package.parent / relative
