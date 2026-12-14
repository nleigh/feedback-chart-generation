from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.formatting.chord_shapes import chord_name
from src.ml.loop_arrangement_refinement import (
    chord_candidate,
    propose_keyboard_loop_chords,
)
from src.ml.tab_note_utils import STANDARD_OPEN_MIDI
from src.ml.vocal_melody import vocal_tail_end


def test_sung_tail_extends_then_stops_at_silence() -> None:
    """A quiet gap cannot connect a later occurrence of the same pitch."""
    times = np.arange(0, 1, 0.02)
    sounding = (times < 0.5) | (times >= 0.66)
    frames = {
        "t": times,
        "f0": np.full_like(times, 220),
        "rms": np.where(sounding, 0.04, 0.0),
        "prob": np.full_like(times, 0.7),
        "voiced": sounding,
    }
    assert vocal_tail_end(
        frames, onset=0, end=0.25, limit=0.9, source_midi=57
    ) == pytest.approx(0.5)
    assert vocal_tail_end(frames, onset=0, end=0.25, limit=0.9, source_midi=69) == 0.25


def test_audio_screen_distinguishes_major_and_minor_grips(tmp_path: Path) -> None:
    """Chord candidates must have source evidence for their deciding third."""
    rate = 16000
    t = np.arange(rate) / rate
    audio = sum(
        0.10 * np.sin(2 * np.pi * 440 * 2 ** ((p - 69) / 12) * t)
        for p in (48, 55, 60, 64, 67, 72)
    )
    stem = tmp_path / "keys.wav"
    sf.write(stem, audio, rate)
    with sf.SoundFile(stem) as handle:
        major = chord_candidate(handle, 0, 1, [8, 10, 10, 9, 8, 8], STANDARD_OPEN_MIDI)
        minor = chord_candidate(handle, 0, 1, [8, 10, 10, 8, 8, 8], STANDARD_OPEN_MIDI)
    assert major["accepted"]
    assert minor["pitch_class_support"][3] == 0
    assert not minor["accepted"]


def test_keyboard_proposals_follow_local_harmony_and_preserve_guitar(
    tmp_path: Path,
) -> None:
    """Plan a keys-dominant loop window while preserving a foreground transition."""
    rate = 16000
    times = np.arange(rate * 3) / rate
    keys = sum(
        amp * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * times)
        for pitch, amp in ((48, 0.12), (52, 0.08), (55, 0.08))
    )
    keys_path, guitar_path = tmp_path / "keys.wav", tmp_path / "guitar.wav"
    sf.write(keys_path, keys, rate)
    sf.write(guitar_path, np.zeros_like(keys), rate)
    arrangement = {
        "beats": [
            dict(time=i / 2, measure=1 if i == 0 else 2 if i == 4 else -1)
            for i in range(5)
        ],
        "notes": [
            dict(t=t, layer="loop_build_rhythm" if t != 1.4 else "lead_foreground")
            for t in (0.0, 0.3, 0.6, 1.0, 1.2, 1.4)
        ],
    }
    with sf.SoundFile(keys_path) as stem, sf.SoundFile(guitar_path) as guitar:
        proposals = propose_keyboard_loop_chords(
            arrangement, stem, guitar, STANDARD_OPEN_MIDI
        )
    assert len(proposals) == 1
    proposal = proposals[0]
    assert (proposal["start"], proposal["end"]) == (0.0, 1.0)
    assert (
        chord_name(
            [
                base + fret
                for base, fret in zip(STANDARD_OPEN_MIDI, proposal["frets"])
                if fret >= 0
            ]
        )
        == "C"
    )
    with sf.SoundFile(keys_path) as stem, sf.SoundFile(keys_path) as guitar:
        assert (
            propose_keyboard_loop_chords(arrangement, stem, guitar, STANDARD_OPEN_MIDI)
            == []
        )
