"""Compatibility entry point for repository operators."""

from __future__ import annotations

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import chart_long_audio_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(chart_long_audio_cli.main())
else:
    sys.modules[__name__] = chart_long_audio_cli
