"""Regression tests for recent-chart hardening fixes across Rhythm, Bass, PM decay, and wound-string voicing."""

from __future__ import annotations

import numpy as np

from src.ml.chart_arrangement_enhancer import (
    build_rhythm_arrangement_notes,
    transcribe_bass_arrangement_from_stem,
)
from src.ml.lead_tab_refiner import detect_guitar_techniques, viterbi_decode_fretboard


class TestRhythmPlayableRangeFilter:
    """Ensure below-tuning candidates (e.g. MIDI 36/39) are never clamped to open low E."""

    def test_filters_below_tuning_notes_without_clamping_to_open_e(self) -> None:
        sr = 22050
        audio = np.zeros(sr * 2, dtype=np.float32)
        raw_notes = [
            {"t": 0.2, "d": 0.2, "string": 0, "fret": 0, "midi": 36},
            {"t": 0.5, "d": 0.2, "string": 0, "fret": 0, "midi": 39},
            {"t": 0.8, "d": 0.2, "string": 0, "fret": 0, "midi": 40},
            {"t": 1.1, "d": 0.2, "string": 1, "fret": 2, "midi": 47},
        ]
        open_midi = [40, 45, 50, 55, 59, 64]
        out = build_rhythm_arrangement_notes(raw_notes, audio, sr, open_midi=open_midi)

        pitches = [open_midi[int(n["string"])] + int(n["fret"]) for n in out]
        assert pitches == [40, 47]


class TestPhantomBassGuards:
    """Ensure near-silent separation residue and isolated bleed bursts produce zero Bass notes."""

    def test_rejects_near_silent_bass_residue_at_minus_100_dbfs(self) -> None:
        sr = 22050
        t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
        # -100 dBFS amplitude (1e-5) with clean E1 (41.2 Hz) impulses
        sig = np.zeros_like(t)
        for onset in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            mask = (t >= onset) & (t < onset + 0.25)
            sig[mask] = 1e-5 * np.sin(2.0 * np.pi * 41.2034 * (t[mask] - onset))
        notes, _ = transcribe_bass_arrangement_from_stem(sig, sr, duration=4.0)
        assert notes == []

    def test_preserves_audible_bass_line_and_rejects_short_cluster_in_long_song(
        self,
    ) -> None:
        sr = 22050
        t_short = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
        audible = np.zeros_like(t_short)
        for onset in (0.5, 1.2, 1.9, 2.6):
            mask = (t_short >= onset) & (t_short < onset + 0.35)
            audible[mask] = 0.2 * np.sin(2.0 * np.pi * 55.0 * (t_short[mask] - onset))
        notes_short, _ = transcribe_bass_arrangement_from_stem(
            audible, sr, duration=4.0
        )
        assert len(notes_short) >= 2

        # Same 3-second burst inside a 60s track should be rejected as isolated bleed
        long_sig = np.zeros(sr * 35, dtype=np.float32)
        long_sig[: len(audible)] = audible
        notes_long, _ = transcribe_bass_arrangement_from_stem(
            long_sig, sr, duration=35.0
        )
        assert notes_long == []


class TestPalmMuteSustainDecayVeto:
    """Ensure ringing warm fundamentals are not misclassified as palm mutes."""

    def test_vetoes_palm_mute_on_ringing_fundamental_but_keeps_damped_mute(
        self,
    ) -> None:
        sr = 22050
        t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False, dtype=np.float32)
        f_g2 = 98.0  # G2 (MIDI 43)
        audio = np.zeros_like(t)

        # Note 1 at t=0.20s: warm ringing open note (sustains through 0.55s, low HF)
        m1 = (t >= 0.20) & (t < 0.60)
        audio[m1] = 0.25 * np.sin(2.0 * np.pi * f_g2 * (t[m1] - 0.20))

        # Note 2 at t=1.20s: genuinely damped palm mute (rapid exponential decay tau=35ms)
        m2 = (t >= 1.20) & (t < 1.60)
        dt2 = t[m2] - 1.20
        audio[m2] = 0.30 * np.exp(-dt2 / 0.035) * np.sin(2.0 * np.pi * f_g2 * dt2)

        notes = [
            {"t": 0.20, "d": 0.09, "string": 0, "fret": 3, "midi": 43},
            {"t": 1.20, "d": 0.09, "string": 0, "fret": 3, "midi": 43},
        ]
        tagged, _ = detect_guitar_techniques(
            notes, audio, sr, open_midi=[40, 45, 50, 55, 59, 64]
        )
        assert "palm_mute" not in (tagged[0].get("techniques") or [])
        assert "palm_mute" in (tagged[1].get("techniques") or [])


class TestWoundStringHighFretMudPenalty:
    """Ensure ambiguous A12/E12 notes prefer upper strings over high-fret wound-string mud."""

    def test_avoids_a_string_fret_12_when_mid_strings_are_available(self) -> None:
        open_midi = [40, 45, 50, 55, 59, 64]
        # MIDI 57 (A3): string 1 fret 12 (A12) vs string 2 fret 7 (D7) vs string 3 fret 2 (G2)
        notes = [
            {
                "t": 0.0,
                "d": 0.2,
                "string": 2,
                "fret": 2,
                "midi": 52,
                "audiofret_probs": {"2,2": 0.9},
            },
            {
                "t": 0.25,
                "d": 0.2,
                "string": 1,
                "fret": 12,
                "midi": 57,
                "audiofret_probs": {"1,12": 0.48, "3,2": 0.45},
            },
            {
                "t": 0.50,
                "d": 0.2,
                "string": 2,
                "fret": 2,
                "midi": 52,
                "audiofret_probs": {"2,2": 0.9},
            },
        ]
        decoded = viterbi_decode_fretboard(notes, open_midi=open_midi)
        assert int(decoded[1]["string"]) >= 2
        assert int(decoded[1]["fret"]) <= 7
