"""Module entrypoint supporting `python -m feedback_chart_generation`."""

from __future__ import annotations

from src.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
