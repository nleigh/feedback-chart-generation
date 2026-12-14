from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.ml.vocal_octave_review import (
    review_chart_vocal_octaves,
    screen_lower_vocal_octave,
)


@pytest.mark.parametrize(
    ("partials", "expected"),
    [
        ((0.025, 0.21, 0.060, 0.015), "review_lower_octave"),
        ((0.0, 0.21, 0.0, 0.060), "insufficient_lower_octave_evidence"),
        ((0.0, 0.0, 0.0, 0.0), "insufficient_lower_octave_evidence"),
    ],
)
def test_octave_screen_rejects_upper_harmonics_and_silence(
    tmp_path: Path, partials: tuple[float, ...], expected: str
) -> None:
    """Opposite-phase stereo still needs both lower odd partials."""
    rate = 16000
    time = np.arange(rate // 4) / rate
    mono = sum(
        amp * np.sin(2 * np.pi * 220 * multiple * time)
        for multiple, amp in enumerate(partials, 1)
    )
    path = tmp_path / "voice.wav"
    sf.write(path, np.column_stack([mono, -mono]), rate)
    with sf.SoundFile(path) as audio:
        result = screen_lower_vocal_octave(audio, 0, 0.25, 69)
        assert result["status"] == expected
        assert screen_lower_vocal_octave(audio, 0, 0.10, 69)["status"] == "too_short"


@pytest.mark.parametrize("backing_multiplier", [0, 2])
def test_weak_odd_partials_need_vocal_stem_contrast(
    tmp_path: Path, backing_multiplier: int
) -> None:
    """Weak partials can prompt review only if they stand out from the backing."""
    rate = 16000
    t = np.arange(rate // 4) / rate
    odd = 0.004 * (np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 660 * t))
    vocals = 0.21 * np.sin(2 * np.pi * 440 * t) + odd
    stem, backing = tmp_path / "vocals.wav", tmp_path / "backing.wav"
    sf.write(stem, vocals, rate)
    sf.write(backing, odd * backing_multiplier, rate)
    with sf.SoundFile(stem) as source, sf.SoundFile(backing) as other:
        result = screen_lower_vocal_octave(source, 0, 0.25, 69, backing=(other,))
    assert result["status"] == "insufficient_lower_octave_evidence"
    assert result["stem_contrast"]["status"] == (
        "review_lower_octave"
        if backing_multiplier == 0
        else "insufficient_stem_contrast"
    )


def test_stem_contrast_rejects_different_recording_lengths(tmp_path: Path) -> None:
    """The backing control must be on the same sample grid."""
    stem, backing = tmp_path / "vocals.wav", tmp_path / "backing.wav"
    sf.write(stem, np.zeros(16000), 16000)
    sf.write(backing, np.zeros(15999), 16000)
    with sf.SoundFile(stem) as source, sf.SoundFile(backing) as other:
        with pytest.raises(ValueError, match="share sample rate and length"):
            screen_lower_vocal_octave(source, 0, 0.25, 69, backing=(other,))


def test_review_chart_vocal_octaves_tolerates_rounded_duration_and_wires_backing(
    tmp_path: Path,
) -> None:
    """Rounded export_duration (~1 ms) succeeds and wires aligned backing stems."""
    rate = 16000
    t = np.arange(rate // 2) / rate
    vocals = (
        0.025 * np.sin(2 * np.pi * 220 * t)
        + 0.21 * np.sin(2 * np.pi * 440 * t)
        + 0.060 * np.sin(2 * np.pi * 660 * t)
    )
    vocal_path = tmp_path / "vocals.wav"
    backing_path = tmp_path / "guitar.wav"
    sf.write(vocal_path, vocals, rate)
    sf.write(backing_path, np.zeros_like(vocals), rate)
    notes = [
        {
            "t": 0.05,
            "d": 0.30,
            "midi": 69,
            "source_midi": 69,
            "string": 5,
            "fret": 5,
            "layer": "vocal_to_guitar",
        }
    ]
    res = review_chart_vocal_octaves(
        notes,
        vocal_path,
        duration=0.501,
        sample_rate=rate,
        backing_paths=(backing_path,),
    )
    assert res["status"] == "screened"
    assert len(res["warnings"]) == 1
    assert res["warnings"][0]["stem_contrast"]["status"] == "review_lower_octave"

    mismatch = review_chart_vocal_octaves(
        notes, vocal_path, duration=0.60, sample_rate=rate
    )
    assert mismatch["status"] == "unavailable"
    assert mismatch["reason"] == "different_audio_timeline"
