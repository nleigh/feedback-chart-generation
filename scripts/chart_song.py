"""Compatibility entry point for specialist charting."""

from __future__ import annotations

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.chart_song_cli import main as main  # noqa: E402

if __name__ == "__main__":
    main()
else:
    from src.pipeline.song_workflow import (
        build_frontier_qa_packet as build_frontier_qa_packet,
        chart_song as chart_song,
        resolve_qa_mode as resolve_qa_mode,
    )
