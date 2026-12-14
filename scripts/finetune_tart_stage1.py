"""Compatibility entry point for the stage1 trainer."""

from __future__ import annotations

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.trainers import stage1 as implementation  # noqa: E402

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
