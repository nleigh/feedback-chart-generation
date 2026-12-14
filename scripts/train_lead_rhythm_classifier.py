"""Compatibility entry point for the role trainer."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.trainers import role as implementation  # noqa: E402

if __name__ == "__main__":
    implementation.main()
else:
    sys.modules[__name__] = implementation
