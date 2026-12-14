from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio.rhythm_listening_packet import _clip


@pytest.mark.parametrize("onset", [0.2, 1.85])
def test_listening_clips_center_an_attack_near_recording_boundaries(
    tmp_path: Path, onset: float
) -> None:
    """Pad unavailable context so the attack stays 550 ms into either clip."""
    rate = 8000
    signal = np.zeros(rate * 2)
    signal[round(onset * rate)] = 0.5
    source, clip = tmp_path / "source.wav", tmp_path / "clip.wav"
    sf.write(source, signal, rate)

    _clip(source, clip, onset)

    output, output_rate = sf.read(clip)
    assert output_rate == rate
    assert len(output) == 9600
    assert np.flatnonzero(output).tolist() == [4400]
