"""Tests for T-PACK-5 QA renders, reliability triage, and synthetic odd-meter bench."""

from __future__ import annotations

import numpy as np

from src.audio.qa_renders import (
    compute_chart_reliability,
    render_beat_click_audio,
    render_stereo_ab_audio,
)
from tests.fixtures.synthetic_bench import generate_synthetic_song_fixture


class TestSyntheticBenchAndQaRenders:
    """Verify T-PACK-5 stereo _AB render, beat-click overlay, reliability triage, and bench."""

    def test_stereo_ab_and_beat_click_renders(self) -> None:
        sr = 22050
        fixture = generate_synthetic_song_fixture(
            bpm=120.0, bars=[4, 4, 2, 4], seed=11, sample_rate=sr
        )
        notes = [
            {
                "t": n["t"],
                "d": 0.25,
                "string": 0,
                "fret": max(0, n["midi"] - 28),
                "midi": n["midi"],
            }
            for n in fixture["notes"][:12]
        ]
        ab = render_stereo_ab_audio(
            fixture["bass_stem"], notes, sr, open_midi=(28, 33, 38, 43, 47, 52)
        )
        assert ab.ndim == 2 and ab.shape[1] == 2
        assert float(np.max(np.abs(ab[:, 0]))) > 0.5
        assert float(np.max(np.abs(ab[:, 1]))) > 0.5

        beats = [
            {"time": t, "measure": (idx // 4) + 1 if t in fixture["downbeats"] else -1}
            for idx, t in enumerate(fixture["beats"])
        ]
        clicks = render_beat_click_audio(fixture["mix"], beats, sr)
        assert clicks.ndim == 1 and len(clicks) == len(fixture["mix"])
        assert float(np.max(np.abs(clicks))) <= 0.96

    def test_chart_reliability_triage_levels(self) -> None:
        high = compute_chart_reliability(
            {"notes": 120, "meter_map": {"downbeat_confidence": 0.92, "odd_bars": []}}
        )
        assert high == {"level": "high", "reasons": []}

        low = compute_chart_reliability(
            {
                "notes": 50,
                "meter_map": {
                    "downbeat_confidence": 0.52,
                    "odd_bars": [1, 2, 3, 4, 5],
                    "unstable_beats_pct": 18.0,
                },
            }
        )
        assert low["level"] == "low"
        assert "doubtful_downbeat" in low["reasons"]
        assert "many_odd_bars" in low["reasons"]
        assert "unsteady_tempo" in low["reasons"]
