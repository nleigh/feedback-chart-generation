from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio.rhythm_transient_review import (
    guitar_attack_groups,
    local_attack_groups,
    review_transient_groups,
    transient_flux,
)


def test_local_review_excludes_nearby_attacks_and_marks_ringing_notes() -> None:
    """Find off-chart peaks from local audio and retain nearby chart controls."""
    guitar = np.zeros(502)
    guitar[[126, 160, 375]] = [4, 6, 3]
    chart = {
        "notes": [
            {"t": 1.0, "s": 0, "f": 3, "sus": 0.5},
            {"t": 1.025, "s": 1, "f": 5, "sus": 0.1},
        ]
    }

    assert local_attack_groups(chart, guitar) == [
        {"kind": "chart_attack", "t": 1.0},
        {"kind": "off_chart_peak", "t": 1.28, "overlapping_sustain": True},
        {"kind": "off_chart_peak", "t": 3.0, "overlapping_sustain": False},
    ]
    assert local_attack_groups(chart, np.zeros_like(guitar)) == [
        {"kind": "chart_attack", "t": 1.0}
    ]


def test_transients_screen_shifted_and_drum_contaminated_attacks() -> None:
    """Multiple strings form one case and only centered guitar evidence ranks."""
    groups = guitar_attack_groups(
        {
            "muted": [
                dict(bar=1, quarter="2", recording_t=1.0),
                dict(bar=1, quarter="2", recording_t=1.009),
                dict(bar=2, quarter="4", recording_t=2.0),
                dict(bar=3, quarter="6", recording_t=3.0),
            ],
            "pitched": [dict(bar=4, quarter="8", recording_t=4.0)],
        }
    )
    guitar, drums = np.zeros(626), np.zeros(626)
    guitar[[125, 250, 375, 384, 500]] = [4, 4, 1, 3, 4]
    drums[250] = 4
    report = review_transient_groups(groups, guitar, drums, 5.0)
    assert [row["attacks"] for row in report["cases"]] == [2, 1, 1, 1]
    assert [row["status"] for row in report["cases"]] == [
        "guitar_transient",
        "guitar_and_drum_transient",
        "unclear",
        "guitar_transient",
    ]
    assert report["counts"]["pitched"]["guitar_transient"] == 1


def test_out_of_phase_stereo_still_yields_a_transient(tmp_path: Path) -> None:
    """Opposite-phase stereo channels retain the attack in the power spectrum."""
    sample_rate = 16000
    samples = np.zeros(sample_rate * 2)
    t = np.arange(320) / sample_rate
    samples[16000:16320] = 0.12 * np.sin(2 * np.pi * 2200 * t)
    path = tmp_path / "opposite.wav"
    sf.write(path, np.column_stack([samples, -samples]), sample_rate)
    flux, duration = transient_flux(path)
    assert flux[121:129].max() > 0.01
    assert flux[:110].max() == 0
    assert duration == 2
