from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio.round_trip_identity import verify_audio_round_trip


def test_round_trip_accepts_same_song_and_rejects_matching_duration_substitutes(
    tmp_path: Path,
) -> None:
    """Require matching content throughout the clip, on the intended sample clock."""
    rate = 22050
    time = np.arange(rate * 3) / rate
    audio = 0.3 * np.column_stack((np.sin(900 * time), np.sin(1700 * time)))
    audio[-100:] = 0
    source = tmp_path / "source.wav"
    output = tmp_path / "decoded.wav"
    sf.write(source, audio, rate)
    sf.write(output, np.pad(audio * 0.8, ((0, 100), (0, 0))), rate)
    identity = verify_audio_round_trip(source, output)
    assert identity.sample_rate == rate
    assert identity.channels == 2
    assert identity.decoded_frames - identity.source_frames == 100
    assert identity.compared_audible_blocks > 1

    wrong_end = audio.copy()
    wrong_end[rate * 2 :] = wrong_end[rate * 2 :, ::-1]
    shifted = np.roll(audio, 40, axis=0)
    uneven = audio.copy()
    uneven[:32768] *= 0.2
    for variant, reason in (
        (wrong_end, "original sample clock"),
        (audio[:, ::-1], "original sample clock"),
        (shifted, "original sample clock"),
        (uneven, "across the recording"),
        (audio[:-rate], "duration"),
        (audio[:-180], "end of the recording"),
        (np.zeros_like(audio), "audible or silent"),
    ):
        sf.write(output, variant, rate)
        with pytest.raises(ValueError, match=reason):
            verify_audio_round_trip(source, output)

    sf.write(output, audio, 44100)
    with pytest.raises(ValueError, match="sample rate"):
        verify_audio_round_trip(source, output)
    sf.write(output, np.zeros_like(audio), rate)
    with pytest.raises(ValueError, match="Silent audio"):
        verify_audio_round_trip(output, output)


def test_round_trip_verifies_audio_on_both_sides_of_the_silence_threshold(
    tmp_path: Path,
) -> None:
    """A small gain change still needs a matching waveform across the boundary."""
    rate = 22050
    time = np.arange(rate) / rate
    source = tmp_path / "source.wav"
    output = tmp_path / "decoded.wav"
    signal = 0.00030 * np.sin(2 * np.pi * 220 * time)
    sf.write(source, signal, rate, subtype="FLOAT")
    sf.write(output, 0.9 * signal, rate, subtype="FLOAT")
    proof = verify_audio_round_trip(source, output)
    assert proof.compared_audible_blocks == 2
    assert proof.lowest_correlation == pytest.approx(1.0)

    substitute = 0.00027 * np.sin(2 * np.pi * 440 * time)
    sf.write(output, substitute, rate, subtype="FLOAT")
    with pytest.raises(ValueError, match="original sample clock"):
        verify_audio_round_trip(source, output)
