"""Focused unit tests for companion bass transcriber."""

from __future__ import annotations

import numpy as np
import pytest

from src.ml.bass_transcriber import (
    build_alt_bass_notes,
    detect_bass_pick_style,
    estimate_bass_f0_2x,
    select_bass_tuning,
    split_repeated_bass_reattacks,
    transcribe_bass_stem,
)


def _karplus_strong_pluck(
    freq_hz: float,
    duration_sec: float,
    sr: int,
    *,
    brightness: float = 0.5,
    decay: float = 0.996,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a deterministic Karplus-Strong plucked bass tone."""
    gen = rng if rng is not None else np.random.default_rng(42)
    n_samples = max(1, int(round(duration_sec * sr)))
    period = max(2, int(round(float(sr) / max(freq_hz, 20.0))))
    # Blend sinusoidal fundamental + broadband noise burst according to brightness
    t_init = np.arange(period, dtype=np.float64) / float(sr)
    noise = gen.uniform(-1.0, 1.0, size=period)
    sine = np.sin(2.0 * np.pi * freq_hz * t_init)
    buf = (1.0 - brightness) * sine + brightness * noise
    buf -= np.mean(buf)
    peak = float(np.max(np.abs(buf))) or 1.0
    buf = (buf / peak) * 0.7

    out = np.zeros(n_samples, dtype=np.float64)
    # Low-pass feedback coefficient controls high-frequency sustain vs. bright pick attack
    lp_alpha = 0.35 + 0.55 * (1.0 - brightness)
    for i in range(n_samples):
        idx = i % period
        val = buf[idx]
        out[i] = val
        nxt = buf[(idx + 1) % period]
        buf[idx] = decay * ((1.0 - lp_alpha) * val + lp_alpha * nxt)
    return out.astype(np.float32)


def _synth_bass_note(
    buf: np.ndarray,
    sr: int,
    t_start: float,
    dur: float,
    midi: int,
    *,
    amp: float = 0.45,
    brightness: float = 0.35,
) -> None:
    """Add a harmonic bass tone with optional bright pick transient into ``buf``."""
    s0 = int(round(t_start * sr))
    n_len = min(int(round(dur * sr)), max(0, len(buf) - s0))
    if n_len <= 0:
        return
    t = np.arange(n_len, dtype=np.float64) / float(sr)
    f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))
    env = np.minimum(1.0, t / 0.008) * np.exp(-t / max(0.18, dur * 0.65))
    sig = (
        0.75 * np.sin(2.0 * np.pi * f0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        + 0.10 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
    ) * env
    if brightness > 0.6:
        # Add realistic 2-8 kHz pick-scrape attack transient (0-35 ms)
        rng = np.random.default_rng(100 + midi + s0)
        pick_env = np.exp(-t / 0.014)
        pick_burst = (
            0.35 * np.sin(2.0 * np.pi * 3200.0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 5100.0 * t)
            + 0.20 * rng.standard_normal(n_len)
        ) * pick_env
        sig = sig + pick_burst * brightness
    buf[s0 : s0 + n_len] += (amp * sig).astype(np.float32)


class TestBassTranscriber:
    """Verify re-attack splitting, tunings down to B0, 2x F0, pick detection, and LUFS gate."""

    def test_sustained_bass_wave_cycles_are_not_attacks(self) -> None:
        for sr in (22050, 44100, 48000):
            for freq in (30.87, 41.2, 55.0):
                t = np.arange(2 * sr) / sr
                mono = np.sin(2 * np.pi * freq * t) * np.exp(-0.4 * t)
                notes = [{"t": 0.0, "d": 2.0, "midi": 28}]
                assert split_repeated_bass_reattacks(notes, mono, sr) == notes

    def test_transcribes_opposite_phase_plucks_without_fade_ghosts(self) -> None:
        sr = 44100
        audio = np.zeros(4 * sr, dtype=np.float32)
        attacks = np.arange(8) * 0.25 + 0.2
        for index, start in enumerate(attacks):
            _synth_bass_note(
                audio,
                sr,
                start,
                2.0 if index == 7 else 0.24,
                33,
                amp=0.5,
                brightness=0.35,
            )
        notes, _, _ = transcribe_bass_stem(np.stack([audio, -audio], axis=1), sr)
        assert [n["midi"] for n in notes] == [33] * 8
        assert np.allclose([n["t"] for n in notes], attacks, atol=0.025)

    def test_overlapping_pitches_do_not_claim_the_same_attack(self) -> None:
        sr = 44100
        audio = np.zeros(2 * sr, dtype=np.float32)
        for t in (0.2, 0.45, 0.7, 0.95, 1.2):
            _synth_bass_note(audio, sr, t, 0.21, 33)
        notes = [
            {"t": 0.2, "dur": 1.4, "midi": 28},
            {"t": 0.45, "dur": 1.15, "midi": 33},
        ]
        result = split_repeated_bass_reattacks(notes, audio, sr)
        assert [n["midi"] for n in result] == [28, 33, 33, 33, 33]
        assert np.allclose(
            [n["t"] for n in result], [0.2, 0.45, 0.7, 0.95, 1.2], atol=0.04
        )
        assert result[0]["dur"] == 1.4
        assert all(n["dur"] == n["d"] for n in result[1:])
        assert notes[1]["dur"] == 1.15

    def test_pedaled_eighth_reattack_splitting_and_zero_tail_ghosts(self) -> None:
        """8 pedaled A1 eighth notes recover >= 7/8 attacks and 0 ghosts in a 2s fade-out."""
        sr = 22050
        # 8 pedaled A1 (MIDI 33, 55 Hz) eighth notes at 120 BPM (0.25s apart), followed by a 2.0s tail.
        total_sec = 4.6
        audio = np.zeros(int(total_sec * sr), dtype=np.float32)
        for k in range(8):
            t_k = 0.20 + k * 0.25
            dur_k = 2.1 if k == 7 else 0.24
            _synth_bass_note(audio, sr, t_k, dur_k, 33, amp=0.50, brightness=0.35)

        # Simulate a single merged sustained note covering all 8 pedaled attacks + 2s fade-out.
        merged = [{"t": 0.20, "d": 3.9, "string": 1, "fret": 0, "midi": 33}]
        split = split_repeated_bass_reattacks(merged, audio, sr, bpm=120.0)

        # Must recover >= 7/8 pedaled attacks in [0.15, 2.20] and 0 ghosts in the fade-out [2.25, 4.50].
        attack_notes = [n for n in split if 0.15 <= float(n["t"]) <= 2.20]
        tail_ghosts = [n for n in split if float(n["t"]) > 2.25]
        assert len(attack_notes) >= 7
        assert len(tail_ghosts) == 0

    def test_tuning_selection_drop_d_and_b_standard(self) -> None:
        """Repeated D1+A1 must select Drop D and repeated B0+E1 must select B Standard."""
        drop_d_notes = [
            {"t": i * 0.25, "d": 0.2, "midi": 26 if i % 2 == 0 else 33}
            for i in range(16)
        ]
        name_d, open_d, off_d = select_bass_tuning(drop_d_notes)
        assert name_d == "Drop D"
        assert open_d[:4] == (26, 33, 38, 43)
        assert off_d[:4] == [-14, -12, -12, -12]

        b_std_notes = [
            {"t": i * 0.25, "d": 0.2, "midi": 23 if i % 2 == 0 else 28}
            for i in range(16)
        ]
        name_b, open_b, off_b = select_bass_tuning(b_std_notes)
        assert name_b == "B Standard"
        assert open_b[:4] == (23, 28, 33, 38)
        assert off_b[:4] == [-17, -17, -17, -17]

    def test_monophonic_reattacks_stop_at_the_next_detected_note(self) -> None:
        """The next detected pitch owns its repeated attacks in a single bass line."""
        sr = 22050
        audio = np.zeros(2 * sr, dtype=np.float32)
        for start, midi in ((0.20, 28), (0.50, 30), (0.75, 30), (1.00, 30)):
            _synth_bass_note(audio, sr, start, 0.20, midi)
        guessed = [
            {"t": 0.20, "d": 1.20, "midi": 28},
            {"t": 0.50, "d": 0.8, "midi": 30},
        ]
        split = split_repeated_bass_reattacks(guessed, audio, sr, monophonic=True)
        prior = [note for note in split if note["midi"] == 28]
        following = [note for note in split if note["midi"] == 30]
        assert max(n["t"] + n["d"] for n in prior) <= 0.50
        assert len(following) >= 3
        assert following[0]["t"] == 0.50
        assert guessed[0]["d"] == 1.20

    def test_2x_speed_f0_accuracy_down_to_b0(self) -> None:
        """2x-speed F0 estimator must track B0 (30.87 Hz, MIDI 23) accurately."""
        sr = 22050
        t = np.arange(int(1.2 * sr), dtype=np.float64) / float(sr)
        f_b0 = 440.0 * (2.0 ** ((23 - 69) / 12.0))  # 30.8677 Hz
        sig = (
            0.70 * np.sin(2.0 * np.pi * f_b0 * t)
            + 0.25 * np.sin(2.0 * np.pi * 2.0 * f_b0 * t)
        ).astype(np.float32)

        contour, _hop_sec = estimate_bass_f0_2x(sig, sr)
        valid = contour[np.isfinite(contour)]
        assert valid.size > 10
        assert abs(float(np.median(valid)) - 23.0) <= 0.25

    def test_pick_vs_fingered_classification(self) -> None:
        """Bright 2-8 kHz attack sets bass_picked=True; warm fingered tone sets bass_picked=False."""
        sr = 22050
        picked_audio = np.zeros(int(2.4 * sr), dtype=np.float32)
        finger_audio = np.zeros(int(2.4 * sr), dtype=np.float32)
        notes = [
            {"t": 0.20 + i * 0.45, "d": 0.35, "string": 0, "fret": 0, "midi": 28}
            for i in range(4)
        ]
        for n in notes:
            _synth_bass_note(
                picked_audio, sr, float(n["t"]), 0.35, 28, amp=0.45, brightness=0.90
            )
            _synth_bass_note(
                finger_audio, sr, float(n["t"]), 0.35, 28, amp=0.45, brightness=0.35
            )

        is_picked, idx_picked = detect_bass_pick_style(picked_audio, sr, notes)
        is_finger, idx_finger = detect_bass_pick_style(finger_audio, sr, notes)
        assert is_picked is True
        assert idx_picked >= 7.0
        assert is_finger is False
        assert idx_finger < 7.0

    def test_relative_lufs_gate_skips_bleed_only_stem_and_alt_bass(self) -> None:
        """A -40 dB bleed-only bass stem against a loud mix must return []."""
        sr = 22050
        t = np.arange(int(2.0 * sr), dtype=np.float64) / float(sr)
        mix = (0.45 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        # -40 dB relative bleed (amplitude 0.01x of mix)
        bleed = (0.004 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)

        notes, _offsets, meta = transcribe_bass_stem(
            bleed, sr, duration=2.0, mix_audio=mix
        )
        assert notes == []
        assert meta["skipped_reason"] == "relative_lufs_below_gate"
        assert float(meta["relative_lufs_db"]) < -35.0

        # Alt. Bass bar skeleton reduces 16 quarter notes to 4 bar-root notes
        dense = [
            {"t": round(i * 0.5, 4), "d": 0.4, "string": 0, "fret": 0, "midi": 28}
            for i in range(16)
        ]
        alt = build_alt_bass_notes(dense, mode="bar")
        assert len(alt) == 4


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
@pytest.mark.parametrize("monophonic", [False, True])
def test_eight_picks_survive_serialization_without_extra_attacks(
    sr: int, monophonic: bool
) -> None:
    from src.ml.tab_note_utils import finalize_arrangement_notes
    from src.pipeline.stages.arrangement_helpers import _serialize_notes_for_arr
    from src.models.chord_events import flatten_chord_notes
    import json

    audio = np.zeros(int(4.6 * sr), dtype=np.float32)
    expected = [0.2 + i * 0.25 for i in range(8)]
    for i, t in enumerate(expected):
        _synth_bass_note(
            audio, sr, t, 2.1 if i == 7 else 0.24, 33, amp=0.50, brightness=0.35
        )
    notes, _, meta = transcribe_bass_stem(
        audio, sr, duration=4.6, mix_audio=audio.copy(), bpm=120, monophonic=monophonic
    )
    playable = finalize_arrangement_notes(notes, duration=4.6)
    wire = _serialize_notes_for_arr(playable, meta["open_midi"], 4.6)
    rows = flatten_chord_notes(json.loads(json.dumps({"notes": wire})))
    assert [r.get("time", r.get("t")) for r in rows] == pytest.approx(
        expected, abs=0.025
    )
    assert [n["midi"] for n in notes] == [33] * 8
