"""Compatibility entry point for the crnn trainer."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.trainers import crnn as implementation  # noqa: E402

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
