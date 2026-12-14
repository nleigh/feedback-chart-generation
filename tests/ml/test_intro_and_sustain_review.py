"""Positive and negative control tests for false-intro screening and sustained-pitch QA."""

from __future__ import annotations

import numpy as np

from src.ml.chart_arrangement_enhancer import transcribe_loop_build_intro_notes
from src.ml.intro_and_sustain_review import (
    review_intro_and_sustained_coverage,
    screen_loop_build_window,
)


def _guitar_note_wave(
    t: np.ndarray,
    onset: float,
    dur: float,
    midi: int,
    amp: float,
) -> np.ndarray:
    f0 = 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))
    out = np.zeros_like(t, dtype=np.float32)
    mask = (t >= onset) & (t < onset + dur)
    dt = t[mask] - onset
    env = np.exp(-dt / max(0.22, dur * 0.8)).astype(np.float32)
    wave = (
        1.0 * np.sin(2.0 * np.pi * f0 * dt)
        + 0.55 * np.sin(2.0 * np.pi * (2.0 * f0) * dt)
        + 0.30 * np.sin(2.0 * np.pi * (3.0 * f0) * dt)
    ).astype(np.float32)
    out[mask] = amp * env * wave
    return out


def _drum_pattern(t: np.ndarray, sr: int, amp: float = 0.25) -> np.ndarray:
    rng = np.random.default_rng(42)
    out = np.zeros_like(t, dtype=np.float32)
    for hit_t in np.arange(0.1, float(t[-1]), 0.5):
        mask = (t >= hit_t) & (t < hit_t + 0.09)
        dt = t[mask] - hit_t
        # Pitch-dropping kick + broadband snare burst (unpitched)
        kick = np.sin(2.0 * np.pi * (120.0 * np.exp(-dt * 12.0)) * dt)
        burst = rng.standard_normal(len(dt)).astype(np.float32) * 0.6
        out[mask] += (amp * np.exp(-dt * 28.0) * (kick + burst)).astype(np.float32)
    return out


class TestLoopBuildIntroScreen:
    """Verify drum-only, piano-led, and speech-only intros are suppressed while real guitar survives."""

    def test_suppresses_drum_only_and_near_silent_guitar_openings(self) -> None:
        sr = 22050
        t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
        drums = _drum_pattern(t, sr, amp=0.28)
        silent_guitar = drums * 1e-5  # ~ -105 dBFS bleed

        res = screen_loop_build_window(
            drums,
            sr,
            guitar_seg=silent_guitar,
            drums_seg=drums,
            mix_seg=drums,
        )
        assert res["allow_guitar_build"] is False
        assert res["classification"] == "drum_only"

        # Without separated stems, -105 dBFS residue must still be suppressed (no CQT max-norm false build)
        res_no_stems = screen_loop_build_window(silent_guitar, sr)
        assert res_no_stems["allow_guitar_build"] is False
        assert res_no_stems["classification"] == "silent"

    def test_suppresses_piano_led_and_speech_only_openings(self) -> None:
        sr = 22050
        t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
        piano = _guitar_note_wave(t, 0.2, 1.5, 55, 0.22) + _guitar_note_wave(
            t, 1.8, 1.5, 66, 0.22
        )
        bleed_guitar = np.zeros_like(t) + 2e-5 * piano

        res_piano = screen_loop_build_window(
            piano,
            sr,
            guitar_seg=bleed_guitar,
            piano_seg=piano,
            mix_seg=piano,
        )
        assert res_piano["allow_guitar_build"] is False
        assert res_piano["classification"] == "piano_led"

        rng = np.random.default_rng(7)
        # Modulated broadband speech-like signal in vocals, silent guitar
        speech_env = (0.5 + 0.5 * np.sin(2.0 * np.pi * 4.2 * t)).astype(np.float32)
        speech = 0.18 * speech_env * rng.standard_normal(len(t)).astype(np.float32)
        res_speech = screen_loop_build_window(
            speech,
            sr,
            guitar_seg=np.zeros_like(t),
            vocals_seg=speech,
            mix_seg=speech,
        )
        assert res_speech["allow_guitar_build"] is False
        assert res_speech["classification"] == "speech_only"

    def test_preserves_quiet_genuine_guitar_under_loud_drums_and_guitar_under_speech(
        self,
    ) -> None:
        sr = 22050
        t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
        drums = _drum_pattern(t, sr, amp=0.30)
        # Bound 2 control: quiet genuine A3 guitar (~ -55 dBFS RMS) with clear harmonics
        quiet_guitar = np.zeros_like(t)
        for onset in (0.4, 1.2, 2.0, 2.8):
            quiet_guitar += _guitar_note_wave(t, onset, 0.55, 57, amp=0.0035)

        res_quiet = screen_loop_build_window(
            quiet_guitar + drums,
            sr,
            guitar_seg=quiet_guitar,
            drums_seg=drums,
            mix_seg=quiet_guitar + drums,
        )
        assert res_quiet["allow_guitar_build"] is True
        assert res_quiet["has_guitar_harmonics"] is True

        # Facebook Story control: repeating guitar riff playing under louder spoken vocals
        rng = np.random.default_rng(11)
        speech = 0.20 * rng.standard_normal(len(t)).astype(np.float32)
        riff_guitar = np.zeros_like(t)
        for onset in (0.2, 1.0, 1.8, 2.6):
            riff_guitar += _guitar_note_wave(t, onset, 0.6, 59, amp=0.025)
        res_under_speech = screen_loop_build_window(
            riff_guitar,
            sr,
            guitar_seg=riff_guitar,
            vocals_seg=speech,
            mix_seg=riff_guitar + speech,
        )
        assert res_under_speech["allow_guitar_build"] is True
        assert res_under_speech["classification"] == "guitar_under_speech"

    def test_distinguishes_recovered_harmonic_other_loop_from_crowd_noise(self) -> None:
        sr = 22050
        t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
        silent_g = np.zeros_like(t)
        # The Lock control: pitched Bb2/F3 loop routed to Other while raw Guitar is silent
        other_loop = np.zeros_like(t)
        for onset in (0.2, 1.2, 2.2, 3.2):
            other_loop += _guitar_note_wave(t, onset, 0.7, 46, amp=0.05)
            other_loop += _guitar_note_wave(t, onset + 0.4, 0.5, 53, amp=0.045)
        res_lock = screen_loop_build_window(
            other_loop,
            sr,
            guitar_seg=silent_g,
            other_seg=other_loop,
            mix_seg=other_loop,
        )
        assert res_lock["allow_guitar_build"] is True
        assert res_lock["classification"] == "recovered_other_loop"

        # Goin' Down South control: broadband crowd noise in Other while raw Guitar is silent
        rng = np.random.default_rng(99)
        crowd = 0.05 * rng.standard_normal(len(t)).astype(np.float32)
        res_crowd = screen_loop_build_window(
            crowd,
            sr,
            guitar_seg=silent_g,
            other_seg=crowd,
            mix_seg=crowd,
        )
        assert res_crowd["allow_guitar_build"] is False
        assert res_crowd["classification"] == "crowd_or_noise"

    def test_transcribe_loop_build_intro_notes_skips_drum_only_window_and_keeps_lead(
        self,
    ) -> None:
        sr = 22050
        t = np.linspace(0.0, 12.0, sr * 12, endpoint=False, dtype=np.float32)
        drums = _drum_pattern(t, sr, amp=0.28)
        guitar = np.zeros_like(t)
        # Guitar enters only at 8.5s (after the 0..8s drum intro)
        guitar += _guitar_note_wave(t, 8.5, 1.0, 52, amp=0.18)
        mix = drums + guitar

        existing_lead = [
            {"t": 8.5, "d": 0.9, "string": 2, "fret": 2, "midi": 52},
        ]
        loop_rep = {
            "loop_detected": True,
            "loop_period_sec": 4.0,
            "build_cycles": [0, 1],
        }
        notes_out, build_wins = transcribe_loop_build_intro_notes(
            existing_lead,
            mix,
            sr,
            loop_report=loop_rep,
            build_clean_audio=guitar,
            stems_audio={"guitar": guitar, "drums": drums},
        )
        # Zero false drum-intro build notes synthesized before 8.5s; Lead note preserved
        assert [n["t"] for n in notes_out] == [8.5]
        assert all(w.get("suppressed_reason") == "drum_only" for w in build_wins)


class TestIntroAndSustainedCoverageReview:
    """Verify Passionfruit sustained-pitch gap detection and bass-vs-guitar attribution."""

    def test_flags_uncovered_and_truncated_guitar_sustains_and_ignores_bass_sustains(
        self,
    ) -> None:
        sr = 22050
        dur = 5.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        guitar = np.zeros_like(t)
        bass = np.zeros_like(t)

        # 1) Truncated sustain at 0.5..1.6s on E3 (MIDI 52): chart only covers 0.08s
        m_e3 = (t >= 0.5) & (t < 1.6)
        f_e3 = 440.0 * (2.0 ** ((52.0 - 69.0) / 12.0))
        guitar[m_e3] += (0.22 * np.sin(2.0 * np.pi * f_e3 * (t[m_e3] - 0.5))).astype(
            np.float32
        )

        # 2) Completely uncovered sustained pitch at 2.2..3.2s on B3 (MIDI 59)
        m_b3 = (t >= 2.2) & (t < 3.2)
        f_b3 = 440.0 * (2.0 ** ((59.0 - 69.0) / 12.0))
        guitar[m_b3] += (0.22 * np.sin(2.0 * np.pi * f_b3 * (t[m_b3] - 2.2))).astype(
            np.float32
        )

        # 3) Bass-dominated sustained pitch at 3.6..4.6s on A2 (MIDI 45): loud in Bass, weak bleed in Guitar
        m_a2 = (t >= 3.6) & (t < 4.6)
        f_a2 = 110.0
        bass[m_a2] += (0.30 * np.sin(2.0 * np.pi * f_a2 * (t[m_a2] - 3.6))).astype(
            np.float32
        )
        guitar[m_a2] += 0.04 * bass[m_a2]

        notes = [
            {"t": 0.50, "d": 0.08, "string": 2, "fret": 2, "midi": 52},
        ]
        report = review_intro_and_sustained_coverage(
            notes,
            sample_rate=sr,
            duration=dur,
            guitar_audio=guitar,
            bass_audio=bass,
            mix_audio=guitar + bass,
        )
        assert report["auto_edits_applied"] is False
        by_midi = {g["midi"]: g for g in report["sustained_coverage_gaps"]}
        assert 52 in by_midi and by_midi[52]["kind"] == "truncated_sustain"
        assert 59 in by_midi and by_midi[59]["kind"] == "uncovered_sustained_pitch"
        assert 45 not in by_midi
