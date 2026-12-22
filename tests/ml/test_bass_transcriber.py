"""Focused unit tests for companion bass transcriber."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

from src.ml.bass_transcriber import (
    build_alt_bass_notes,
    detect_bass_pick_style,
    estimate_bass_f0_2x,
    select_bass_tuning,
    split_repeated_bass_reattacks,
    transcribe_bass_stem,
)
from src.ml.tab_note_utils import note_dur, note_fret, note_string, note_time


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
        """8 pedaled A1 eighth notes recover eight attacks and 0 ghosts in a 2s fade-out."""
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

        attack_notes = [n for n in split if 0.15 <= float(n["t"]) <= 2.20]
        tail_ghosts = [n for n in split if float(n["t"]) > 2.25]
        assert [n["t"] for n in attack_notes] == pytest.approx(
            [0.2 + k * 0.25 for k in range(8)], abs=0.025
        )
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


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
@pytest.mark.parametrize("monophonic", [False, True])
@pytest.mark.parametrize("spacing_ms", [75, 100, 125, 150, 250])
@pytest.mark.parametrize("gap_ms", [10, 35])
def test_separated_attacks_survive_feedpak(
    tmp_path: Path,
    sr: int,
    monophonic: bool,
    spacing_ms: int,
    gap_ms: int,
) -> None:
    from src.ml.tab_note_utils import (
        finalize_arrangement_notes,
        write_validated_feedpak,
    )
    from src.pipeline.stages.arrangement_helpers import _serialize_notes_for_arr
    from src.models.chord_events import flatten_chord_notes

    audio = np.zeros(int(4.6 * sr), dtype=np.float32)
    expected = [0.2 + i * (spacing_ms / 1000) for i in range(8)]
    for i, t in enumerate(expected):
        _synth_bass_note(
            audio, sr, t, 2.1 if i == 7 else (spacing_ms - gap_ms) / 1000, 33, amp=0.50
        )
    merged = [dict(t=0.2, d=3.9, string=1, fret=0, midi=33)]
    split = split_repeated_bass_reattacks(
        merged, audio, sr, monophonic=monophonic, refine_reattacks=True
    )
    assert [n["t"] for n in split] == pytest.approx(expected, abs=0.025)
    notes, offsets, meta = transcribe_bass_stem(
        audio,
        sr,
        duration=4.6,
        mix_audio=audio.copy(),
        bpm=120,
        monophonic=monophonic,
        refine_reattacks=True,
    )
    assert meta["rapid_attack_candidates"] == (8 if spacing_ms <= 150 else 0)
    assert [n["midi"] for n in notes] == [33] * 8
    playable = finalize_arrangement_notes(notes, duration=4.6)
    member = "arrangements/bass.json"
    bass = dict(name="Bass", capo=0, tuning=offsets)
    manifest = dict(
        title="Fast repeats",
        artist="Generated",
        duration=4.6,
        feedpak_version="1.2.0",
        stems=[dict(id="full", file="stems/full.wav", default=True)],
        arrangements=[dict(**bass, id="bass", type="rhythm", file=member)],
    )
    chart = dict(
        **bass,
        notes=_serialize_notes_for_arr(playable, meta["open_midi"], 4.6),
        beats=[
            dict(time=i * 0.5, measure=i // 4 + 1 if i % 4 == 0 else -1)
            for i in range(10)
        ],
    )
    stem = tmp_path / "bass.wav"
    sf.write(stem, audio, sr)
    path = write_validated_feedpak(
        tmp_path / "bass.feedpak",
        manifest,
        {member: chart},
        stem_files={"stems/full.wav": stem},
    )
    with ZipFile(path) as package:
        rows = flatten_chord_notes(json.loads(package.read(member)))
    actual = [note_time(r) for r in rows]
    assert actual == pytest.approx(expected, abs=0.025)
    assert actual == pytest.approx([n["t"] for n in playable], abs=0.0001)
    assert all(meta["open_midi"][note_string(r)] + note_fret(r) == 33 for r in rows)
    assert all(
        note_time(a) + note_dur(a) <= note_time(b) + 0.0001
        for a, b in zip(rows, rows[1:])
    )


@pytest.mark.parametrize("refined", [False, True])
def test_bass_layout_preserves_attacks_and_relative_level(refined: bool) -> None:
    """Keep the sample clock across stereo orientations and phase reversal."""
    sr = 22050
    audio = np.zeros(sr * 3, dtype=np.float32)
    starts = [0.2 + i * 0.25 for i in range(5)]
    for i, t in enumerate(starts):
        _synth_bass_note(audio, sr, t, 1.4 if i == 4 else 0.24, 33, amp=0.5)
    merged = [dict(t=0.2, d=2.4, string=1, fret=0, midi=33)]
    expected = split_repeated_bass_reattacks(
        merged, audio, sr, refine_reattacks=refined
    )
    assert [n["t"] for n in expected] == pytest.approx(starts, abs=0.025)
    with pytest.raises(ValueError, match="mono or stereo"):
        split_repeated_bass_reattacks(merged, np.zeros((3, sr)), sr)
    for sign in (1, -1):
        stereo = np.stack([audio, sign * audio])
        for layout in (stereo, stereo.T, audio[:, None], audio[None, :]):
            split = split_repeated_bass_reattacks(
                merged, layout, sr, refine_reattacks=refined
            )
            assert split == expected
        for layout in (stereo, stereo.T):
            notes, _, meta = transcribe_bass_stem(
                layout, sr, mix_audio=layout.T, refine_reattacks=refined
            )
            assert meta["relative_lufs_db"] == 0
            assert [n["midi"] for n in notes] == [33] * len(starts)
            assert [n["t"] for n in notes] == pytest.approx(starts, abs=0.025)


@pytest.mark.parametrize("spacing_ms", [80, 90, 115, 125])
def test_fast_controls_at_gap_limits_with_inverted_channels(
    monkeypatch: pytest.MonkeyPatch, spacing_ms: int
) -> None:
    sr = 44100
    audio = np.zeros(sr * 3, dtype=np.float32)
    expected = [0.21 + i * spacing_ms / 1000 for i in range(7)]
    for i, t in enumerate(expected):
        _synth_bass_note(
            audio,
            sr,
            t,
            1.9 if i == 6 else spacing_ms / 1000 - 0.012,
            33,
            brightness=0.9,
        )
    stereo = np.stack([audio, -audio], axis=1)
    monkeypatch.delenv("RS_BASS_REATTACK_REFINEMENT", raising=False)
    original, _, _ = transcribe_bass_stem(stereo, sr)
    monkeypatch.setenv("RS_BASS_REATTACK_REFINEMENT", "1")
    notes, _, meta = transcribe_bass_stem(stereo, sr)
    assert meta["rapid_attack_candidates"] == len(expected)
    assert [n["t"] for n in notes] == pytest.approx(expected, abs=0.01)
    baseline, _, _ = transcribe_bass_stem(stereo, sr, refine_reattacks=False)
    assert baseline == original


@pytest.mark.parametrize("midi", [23, 28, 33])
def test_fast_mode_rejects_sustains_slides_tremolo_and_kick_bleed(midi: int) -> None:
    sr = 48000
    t = np.arange(2 * sr) / sr
    frequency = 440 * 2 ** ((midi - 69) / 12)
    ringing = np.sin(2 * np.pi * frequency * t) * np.exp(-0.4 * t)
    glissando = np.sin(2 * np.pi * (frequency * t + 6 * t**2))
    tremolo = ringing * (1 + 0.15 * np.sin(2 * np.pi * 9 * t))
    kicks = 0.1 * np.sin(2 * np.pi * 70 * t) * np.exp(-60 * (t % 0.125))
    notes = [dict(t=0.0, d=2.0, midi=midi)]
    for audio in (ringing, glissando, tremolo, ringing + kicks):
        assert (
            split_repeated_bass_reattacks(notes, audio, sr, refine_reattacks=True)
            == notes
        )


@pytest.mark.parametrize("midi", [23, 28, 33, 38])
def test_full_stem_does_not_split_a_continuous_bass_tone(midi: int) -> None:
    """Exercise energy and flux false positives as well as envelope splitting."""
    sr = 48000
    audio = np.zeros(4 * sr, dtype=np.float32)
    _synth_bass_note(audio, sr, 0.2, 2.5, midi)
    t = np.arange(len(audio)) / sr
    bleed = audio.copy()
    for k in range(8):
        dt = t - 0.3 - k * 0.14
        bleed += (
            0.1
            * np.sin(2 * np.pi * (80 * dt - 100 * dt**2))
            * (dt >= 0)
            * np.exp(-np.maximum(0, dt) * 32)
        )
    modulation = np.cos(2 * np.pi * 7 * t)
    for stem in (
        audio,
        bleed,
        audio * (1 - 0.4 * modulation),
        audio * (1 - 0.7 * modulation),
    ):
        notes, _, meta = transcribe_bass_stem(stem, sr, refine_reattacks=True)
        assert [n["t"] for n in notes] == pytest.approx([0.2], abs=0.025)
        if stem is audio or stem is bleed:
            assert (
                meta["open_midi"][note_string(notes[0])] + note_fret(notes[0]) == midi
            )
        merged = [dict(t=0.2, d=2.5, midi=midi)]
        assert (
            split_repeated_bass_reattacks(merged, stem, sr, refine_reattacks=True)
            == merged
        )


@pytest.mark.parametrize(
    "spacing_ms,gap_ms,brightness", [(150, -5, 0.9), (175, 10, 0.35), (250, 10, 0.35)]
)
def test_soft_repetitions_preserved_across_overlap_and_spacing_limits(
    spacing_ms: int, gap_ms: int, brightness: float
) -> None:
    """Protect soft attacks between stronger picks, including ringing overlaps."""
    sr = 44100
    audio = np.zeros(int(sr * 3.7), dtype=np.float32)
    expected = [0.2 + i * spacing_ms / 1000 for i in range(8)]
    for i, time in enumerate(expected):
        _synth_bass_note(
            audio,
            sr,
            time,
            (spacing_ms - gap_ms) / 1000 if i < 7 else 0.8,
            33,
            amp=0.4 if i % 2 == 0 else 0.2,
            brightness=brightness,
        )
    notes, _, _ = transcribe_bass_stem(audio, sr, refine_reattacks=True)
    assert [n["t"] for n in notes] == pytest.approx(expected, abs=0.025)
    assert [n["midi"] for n in notes] == [33] * len(expected)
