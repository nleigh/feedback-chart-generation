"""Tests for 4-stem neural song structure segmentation wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.ml.structure_segmenter import (
    map_allin1_label_to_section,
    segment_song_structure_sota,
    snap_boundary_to_downbeat,
)


class TestStructureSegmenter:
    """Verify pre-demixed bypass, downbeat snapping, looper overrides, and fallback."""

    def test_pre_demixed_stems_bypass_demix_and_snap_to_downbeats(
        self, tmp_path: Path
    ) -> None:
        stems_dir = tmp_path / "stems"
        stems_dir.mkdir()
        for name in ("drums", "bass", "vocals", "other"):
            (stems_dir / f"{name}.wav").write_bytes(b"RIFF")

        captured: dict[str, Any] = {}

        def _fake_allin1(
            *, audio_path: Any, stems_dir: Any, demix: bool
        ) -> list[dict[str, Any]]:
            captured["demix"] = demix
            return [
                {"start": 0.0, "end": 8.12, "label": "intro"},
                {"start": 8.12, "end": 16.08, "label": "verse"},
                {"start": 16.08, "end": 24.15, "label": "inst"},
                {"start": 24.15, "end": 32.0, "label": "outro"},
            ]

        beats = [
            {"time": round(i * 0.5, 4), "measure": (i // 4) + 1 if i % 4 == 0 else -1}
            for i in range(64)
        ]
        # High-register notes with bends in 16..24s so "inst" maps to "solo"
        notes = [
            {
                "t": 16.5 + i * 0.5,
                "d": 0.3,
                "string": 4,
                "fret": 12,
                "midi": 71,
                "techniques": ["bend"],
            }
            for i in range(6)
        ]
        sections, meta = segment_song_structure_sota(
            notes,
            beats=beats,
            duration=32.0,
            stems_dir=stems_dir,
            analyzer_fn=_fake_allin1,
        )
        assert captured["demix"] is False
        assert meta["backend"] == "allin1"
        assert meta["pre_demixed_used"] is True
        assert [s["time"] for s in sections] == [0.0, 8.0, 16.0, 24.0]
        assert [s["name"] for s in sections] == ["intro", "verse", "solo", "outro"]

    def test_preserves_looper_build_sections_and_heuristic_fallback(self) -> None:
        beats = [{"time": float(i * 2.0), "measure": i + 1} for i in range(10)]
        notes = [
            {
                "t": 1.0,
                "d": 0.4,
                "string": 0,
                "fret": 3,
                "midi": 43,
                "layer": "loop_build_rhythm",
            },
            {
                "t": 3.0,
                "d": 0.4,
                "string": 0,
                "fret": 3,
                "midi": 43,
                "layer": "loop_build_rhythm",
            },
            {
                "t": 9.0,
                "d": 0.4,
                "string": 4,
                "fret": 12,
                "midi": 71,
                "layer": "lead_foreground",
            },
        ]

        def _fake_allin1(**_kwargs: Any) -> list[dict[str, Any]]:
            return [
                {"start": 0.0, "end": 8.0, "label": "intro"},
                {"start": 8.0, "end": 18.0, "label": "chorus"},
            ]

        secs, _ = segment_song_structure_sota(
            notes, beats=beats, duration=18.0, analyzer_fn=_fake_allin1
        )
        assert secs[0]["name"] == "loop_build_rhythm"
        assert secs[1]["name"] == "chorus"

        # Graceful fallback when allow_allin1=False
        fb_secs, fb_meta = segment_song_structure_sota(
            notes, beats=beats, duration=18.0, allow_allin1=False
        )
        assert fb_meta["backend"] == "heuristic_chroma"
        assert len(fb_secs) >= 1
        assert snap_boundary_to_downbeat(4.15, [0.0, 2.0, 4.0, 6.0]) == 4.0
        assert map_allin1_label_to_section("break") == "bridge"
