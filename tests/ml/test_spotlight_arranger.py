"""Unit tests for the multi-instrument spotlight arranger and tuning lock."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.ml.spotlight_arranger import (
    apply_spotlight_arrangement,
    build_spotlight_phrases,
    demud_high_wound_notes,
    extract_monophonic_stem_notes,
    extract_piano_skyline_notes,
    fold_midi_to_guitar_range,
    fold_phrase_pitches_to_guitar,
    lock_phrase_hand_box,
    resolve_forced_tuning,
    select_spotlight_phrases,
)
from src.ml.tab_note_utils import STANDARD_OPEN_MIDI


def _sine_melody(
    sr: int, duration: float, events: list[tuple[float, float, int]], amp: float = 0.25
) -> np.ndarray:
    y = np.zeros(int(sr * duration), dtype=np.float32)
    for t0, dur, midi in events:
        i0 = max(0, int(t0 * sr))
        i1 = min(len(y), int((t0 + dur) * sr))
        if i1 <= i0:
            continue
        t = np.arange(i1 - i0, dtype=np.float32) / float(sr)
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, (t[-1] - t + 1e-4) / 0.03)
        y[i0:i1] += (amp * env * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    return y


class TestForcedTuningAndFolding:
    """Verify forced E-standard tuning resolution and phrase octave folding."""

    def test_resolve_forced_tuning_aliases(self) -> None:
        e_std = resolve_forced_tuning("e_standard")
        assert e_std is not None
        assert e_std["tuning_name"] == "E Standard"
        assert e_std["open_midi"] == list(STANDARD_OPEN_MIDI)
        assert e_std["tuning_offsets"] == [0, 0, 0, 0, 0, 0]
        assert e_std["capo"] == 0
        assert resolve_forced_tuning("auto") is None
        assert resolve_forced_tuning(None) is None

    def test_resolve_forced_tuning_rejects_unknown(self) -> None:
        with pytest.raises(ValueError, match="Unsupported force_tuning"):
            resolve_forced_tuning("open_z_major")

    def test_fold_midi_and_phrase_bass_up_octave(self) -> None:
        assert fold_midi_to_guitar_range(33, STANDARD_OPEN_MIDI) == 45
        assert fold_midi_to_guitar_range(95, STANDARD_OPEN_MIDI) == 83
        bass_phrase = [
            {"t": 0.5, "d": 0.4, "midi": 33},
            {"t": 1.0, "d": 0.4, "midi": 36},
            {"t": 1.5, "d": 0.4, "midi": 38},
        ]
        folded = fold_phrase_pitches_to_guitar(
            bass_phrase, STANDARD_OPEN_MIDI, target_center_midi=55.0
        )
        assert [n["midi"] for n in folded] == [57, 60, 62]
        assert [n["source_midi"] for n in folded] == [33, 36, 38]


class TestDemudAndPhraseSelection:
    """Verify wound-string de-mudding and Viterbi spotlight phrase selection."""

    def test_lock_phrase_hand_box_eliminates_fast_teleport(self) -> None:
        notes = [
            {"t": 1.0, "d": 0.2, "string": 5, "fret": 6, "midi": 70},
            {"t": 1.2, "d": 0.2, "string": 3, "fret": 15, "midi": 70},
            {"t": 1.5, "d": 0.2, "string": 4, "fret": 9, "midi": 68},
        ]
        out, reboxed = lock_phrase_hand_box(notes, STANDARD_OPEN_MIDI)
        assert reboxed == 1
        assert out[1]["string"] == 5 and out[1]["fret"] == 6
        assert STANDARD_OPEN_MIDI[out[1]["string"]] + out[1]["fret"] == 70

    def test_demud_shifts_muddy_double_stop_up_string_set(self) -> None:
        notes = [
            {"t": 1.0, "d": 0.4, "string": 1, "fret": 11, "midi": 56},  # A2 f11 (G#3)
            {"t": 1.0, "d": 0.4, "string": 2, "fret": 11, "midi": 61},  # D3 f11 (C#4)
        ]
        out, moved = demud_high_wound_notes(notes, STANDARD_OPEN_MIDI)
        assert moved == 2
        assert [(n["string"], n["fret"]) for n in out] == [(2, 6), (3, 6)]

    def test_demud_shifts_high_wound_notes_preserving_pitch(self) -> None:
        notes = [
            {
                "t": 1.0,
                "d": 0.5,
                "string": 0,
                "fret": 14,
                "midi": 54,
            },  # F#3 on E2 f14 -> D3 f4
            {
                "t": 2.0,
                "d": 0.5,
                "string": 1,
                "fret": 12,
                "midi": 57,
            },  # A3 on A2 f12 -> D3 f7
            {
                "t": 3.0,
                "d": 0.5,
                "string": 0,
                "fret": 3,
                "midi": 43,
            },  # G2 stays on E2 f3
        ]
        out, moved = demud_high_wound_notes(notes, STANDARD_OPEN_MIDI)
        assert moved == 2
        assert out[0]["string"] >= 2 and out[0]["fret"] <= 12
        assert STANDARD_OPEN_MIDI[out[0]["string"]] + out[0]["fret"] == 54
        assert out[1]["string"] >= 2 and out[1]["fret"] <= 12
        assert STANDARD_OPEN_MIDI[out[1]["string"]] + out[1]["fret"] == 57
        assert out[2]["string"] == 0 and out[2]["fret"] == 3

    def test_select_spotlight_phrases_applies_hysteresis(self) -> None:
        scores = [
            {
                "guitar_lead": 2.0,
                "piano_lead": 0.5,
                "sax_lead": -1.0,
                "vocal_lead": -1.0,
                "bass_groove": -1.0,
                "rhythm_chord": -1.0,
            },
            {
                "guitar_lead": 1.85,
                "piano_lead": 1.95,
                "sax_lead": -1.0,
                "vocal_lead": -1.0,
                "bass_groove": -1.0,
                "rhythm_chord": -1.0,
            },
            {
                "guitar_lead": 2.0,
                "piano_lead": 0.5,
                "sax_lead": -1.0,
                "vocal_lead": -1.0,
                "bass_groove": -1.0,
                "rhythm_chord": -1.0,
            },
            {
                "guitar_lead": -1.0,
                "piano_lead": 2.1,
                "sax_lead": 0.2,
                "vocal_lead": -1.0,
                "bass_groove": -1.0,
                "rhythm_chord": -1.0,
            },
            {
                "guitar_lead": -1.0,
                "piano_lead": 2.0,
                "sax_lead": 0.2,
                "vocal_lead": -1.0,
                "bass_groove": -1.0,
                "rhythm_chord": -1.0,
            },
        ]
        chosen = select_spotlight_phrases(scores, switch_penalty=0.30)
        assert chosen == [
            "guitar_lead",
            "guitar_lead",
            "guitar_lead",
            "piano_lead",
            "piano_lead",
        ]

    def test_build_spotlight_phrases_from_beats(self) -> None:
        beats = [
            {"time": float(i) * 0.5, "measure": (i // 4) + 1 if i % 4 == 0 else -1}
            for i in range(32)
        ]
        phrases = build_spotlight_phrases(16.0, beats, bars_per_phrase=2)
        assert len(phrases) == 4
        assert phrases[0][0] == 0.0
        assert phrases[-1][1] == 16.0


class TestSpotlightArrangementEndToEnd:
    """Verify spotlight fills silent guitar gaps with piano/sax/bass stems."""

    def test_fills_silent_guitar_with_piano_and_sax(self, tmp_path: Path) -> None:
        sr = 22050
        dur = 8.0
        # First 4s: piano plays; guitar silent. Next 4s: sax plays; guitar silent.
        piano_mono = _sine_melody(
            sr,
            dur,
            [
                (0.4, 0.45, 64),
                (1.0, 0.45, 67),
                (1.6, 0.45, 69),
                (2.2, 0.45, 71),
                (2.8, 0.55, 72),
            ],
        )
        sax_mono = _sine_melody(
            sr,
            dur,
            [
                (4.3, 0.5, 69),
                (5.0, 0.5, 71),
                (5.7, 0.5, 72),
                (6.4, 0.5, 74),
                (7.1, 0.5, 76),
            ],
        )
        silent = np.zeros((int(sr * dur), 2), dtype=np.float32)

        p_wav = tmp_path / "piano.wav"
        s_wav = tmp_path / "other.wav"
        g_wav = tmp_path / "guitar.wav"
        sf.write(p_wav, np.column_stack([piano_mono, piano_mono]), sr)
        sf.write(s_wav, np.column_stack([sax_mono, sax_mono]), sr)
        sf.write(g_wav, silent, sr)

        assert len(extract_piano_skyline_notes(piano_mono, sr)) >= 3
        assert (
            len(
                extract_monophonic_stem_notes(
                    sax_mono, sr, fmin_hz=110.0, fmax_hz=1200.0, layer="sax_lead"
                )
            )
            >= 3
        )

        arranged, guide_audio, report = apply_spotlight_arrangement(
            guitar_notes=[],
            guitar_audio=silent,
            sample_rate=sr,
            stems={"guitar": str(g_wav), "piano": str(p_wav), "other": str(s_wav)},
            beats=None,
            open_midi=STANDARD_OPEN_MIDI,
            work_dir=tmp_path / "spot",
        )
        assert report["mode"] == "spotlight"
        assert report["inserted"] >= 6
        assert report["paired_guide_audio"] is True
        assert report["role_note_counts"]["piano_lead"] >= 3
        assert report["role_note_counts"]["sax_lead"] >= 3
        assert len(arranged) >= 6
        assert float(np.max(np.abs(guide_audio))) > 0.05
        for n in arranged:
            assert 0 <= int(n["string"]) < 6
            assert 0 <= int(n["fret"]) <= 18
