"""Tests for the 5-stage Lead Guitar tablature post-processor and refiner."""

from __future__ import annotations

import numpy as np
import pytest

from src.ml.lead_tab_refiner import (
    STANDARD_OPEN_MIDI,
    annotate_note_acoustics,
    compute_stereo_cqt_and_flux,
    consolidate_micro_retriggers,
    detect_chord_shapes,
    detect_guitar_techniques,
    estimate_delay_tap_sec,
    estimate_note_inharmonicity,
    expected_string_inharmonicity,
    filter_lead_arrangement,
    generate_fret_hand_anchors,
    merge_multidetector_candidates,
    refine_lead_tab,
    repair_pitch_mismatches_and_chord_swaps,
    sanitize_same_string_intervals,
    score_lead_voice_attribution,
    separate_repeating_loop_and_lead,
    suppress_delay_echoes_and_harmonic_ghosts,
    suppress_isolated_open_string_glitches,
    verify_and_correct_semitone_bleed,
    viterbi_decode_fretboard,
)


def _synth_note(
    audio: np.ndarray,
    sr: int,
    start_sec: float,
    dur_sec: float,
    midi_pitch: int,
    amp_h1: float = 0.25,
    amp_h2: float = 0.08,
) -> None:
    i0 = max(0, int(round(start_sec * sr)))
    i1 = min(len(audio), int(round((start_sec + dur_sec) * sr)))
    if i1 <= i0:
        return
    t = np.arange(i1 - i0, dtype=np.float32) / float(sr)
    f0 = 440.0 * (2.0 ** ((midi_pitch - 69) / 12.0))
    env = np.exp(-2.5 * t).astype(np.float32)
    wave = (
        amp_h1 * np.sin(2.0 * np.pi * f0 * t)
        + amp_h2 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
    ).astype(np.float32) * env
    audio[i0:i1] += wave


class TestLeadTabRefiner:
    """Validate pitch lock, soft role attribution, de-echo, and Viterbi decoding."""

    def test_viterbi_decodes_pitch_only_sequences(self) -> None:
        notes = [
            {"t": index * 0.2, "d": 0.15, "midi": 57 + index % 6} for index in range(18)
        ]
        out_of_range = {"t": 12.0, "d": 0.15, "midi": 100}
        decoded = viterbi_decode_fretboard([*notes, out_of_range])
        assert len(decoded) == len(notes)
        assert [
            STANDARD_OPEN_MIDI[note["string"]] + note["fret"] for note in decoded
        ] == [note["midi"] for note in notes]
        assert "string" not in notes[0]
        assert viterbi_decode_fretboard([out_of_range]) == []

    def test_repair_pitch_mismatches_and_reversed_chord_swaps(self) -> None:
        raw_notes = [
            {"t": 1.0, "d": 0.4, "string": 4, "fret": 3, "midi": 50},
            {"t": 1.0, "d": 0.4, "string": 2, "fret": 0, "midi": 62},
            {"t": 1.5, "d": 0.4, "string": 0, "fret": 0, "midi": 64},
        ]
        repaired, count = repair_pitch_mismatches_and_chord_swaps(raw_notes)
        assert count == 3
        for note in repaired:
            sounding = STANDARD_OPEN_MIDI[note["string"]] + note["fret"]
            assert sounding == note["midi"]
        chord_strings = {n["string"] for n in repaired if n["t"] == 1.0}
        assert len(chord_strings) == 2

    def test_verify_and_correct_semitone_bleed_b3_vs_c4(self) -> None:
        sr = 22050
        audio = np.zeros(sr * 3, dtype=np.float32)
        _synth_note(audio, sr, 0.5, 0.35, 59, amp_h1=0.30, amp_h2=0.14)
        _synth_note(audio, sr, 1.2, 0.35, 59, amp_h1=0.30, amp_h2=0.14)

        notes = [
            {"t": 0.5, "d": 0.3, "string": 4, "fret": 0, "midi": 59},
            {"t": 1.2, "d": 0.3, "string": 4, "fret": 1, "midi": 60},
        ]
        fixed, count = verify_and_correct_semitone_bleed(notes, audio, sr)
        assert count == 1
        assert fixed[1]["midi"] == 59
        assert STANDARD_OPEN_MIDI[fixed[1]["string"]] + fixed[1]["fret"] == 59

    @pytest.mark.parametrize("protect_repeats", [False, True])
    def test_suppress_delay_echoes_and_coincident_octave_ghosts(
        self, protect_repeats: bool
    ) -> None:
        sr = 22050
        audio = np.zeros(sr * 5, dtype=np.float32)
        tau = 0.328
        base_times = [0.5, 1.3, 2.1, 2.9]
        notes: list[dict[str, float | int]] = []

        for idx, t0 in enumerate(base_times):
            _synth_note(audio, sr, t0, 0.25, 67, amp_h1=0.32, amp_h2=0.12)
            notes.append({"t": t0, "d": 0.2, "string": 5, "fret": 3, "midi": 67})
            t_echo = round(t0 + tau, 3)
            _synth_note(audio, sr, t_echo, 0.20, 67, amp_h1=0.10, amp_h2=0.03)
            notes.append({"t": t_echo, "d": 0.18, "string": 5, "fret": 3, "midi": 67})
            if idx == 0:
                notes.append(
                    {"t": t0 + 0.005, "d": 0.18, "string": 5, "fret": 15, "midi": 79}
                )

        kept, stats = suppress_delay_echoes_and_harmonic_ghosts(
            notes, audio, sr, protect_repeated_attacks=protect_repeats
        )
        echo_probe = [
            {
                "t": t0 if is_dry else round(t0 + tau, 3),
                "midi": 67,
                "h1_db": -12.0 if is_dry else -22.0,
            }
            for t0 in base_times
            for is_dry in (True, False)
        ]
        est_tau = estimate_delay_tap_sec(echo_probe)
        assert est_tau is not None
        assert abs(est_tau - tau) <= 0.015
        assert stats["dropped_octave_ghosts"] == 1
        assert stats["dropped_delay_echoes"] >= 3
        assert len(kept) == len(base_times)
        assert {round(n["t"], 3) for n in kept} == set(base_times)
        assert all(n["midi"] == 67 for n in kept)

    def test_soft_lead_voice_attribution_resists_register_trap(self) -> None:
        sr = 22050
        guitar = np.zeros(sr * 2, dtype=np.float32)
        lead = np.zeros(sr * 2, dtype=np.float32)
        rhythm = np.zeros(sr * 2, dtype=np.float32)

        _synth_note(guitar, sr, 0.4, 0.3, 45, amp_h1=0.20, amp_h2=0.06)
        _synth_note(guitar, sr, 0.4, 0.3, 64, amp_h1=0.28, amp_h2=0.15)
        _synth_note(rhythm, sr, 0.4, 0.3, 45, amp_h1=0.22, amp_h2=0.06)
        _synth_note(rhythm, sr, 0.4, 0.3, 64, amp_h1=0.20, amp_h2=0.04)
        _synth_note(lead, sr, 0.4, 0.3, 64, amp_h1=0.05, amp_h2=0.16)

        notes = [
            {"t": 0.4, "d": 0.3, "string": 1, "fret": 0, "midi": 45},
            {"t": 0.4, "d": 0.3, "string": 5, "fret": 0, "midi": 64},
        ]
        scored = score_lead_voice_attribution(
            notes,
            guitar,
            sr,
            lead_audio=lead,
            rhythm_audio=rhythm,
            monophonic_looper_mode=True,
        )
        lead_only = filter_lead_arrangement(scored)
        assert len(lead_only) == 1
        assert lead_only[0]["midi"] == 64

    def test_out_of_phase_stereo_and_register_trap_regime_preserve_lead(
        self,
    ) -> None:
        sr = 22050
        mono_line = np.zeros(sr * 2, dtype=np.float32)
        _synth_note(mono_line, sr, 0.4, 0.4, 54, amp_h1=0.28, amp_h2=0.14)
        stereo_guitar = np.stack([mono_line, -mono_line], axis=-1)
        stereo_rhythm = np.stack([mono_line * 0.9, -mono_line * 0.9], axis=-1)
        stereo_lead = np.stack([mono_line * 0.15, -mono_line * 0.15], axis=-1)

        notes = [{"t": 0.4, "d": 0.4, "string": 2, "fret": 4, "midi": 54}]
        scored = score_lead_voice_attribution(
            notes,
            stereo_guitar,
            sr,
            lead_audio=stereo_lead,
            rhythm_audio=stereo_rhythm,
        )
        assert scored[0]["register_trap_regime"] is True
        assert scored[0]["h1_db"] > -35.0
        assert len(filter_lead_arrangement(scored)) == 1

    def test_closed_box_arpeggio_maps_case_f_pitches_to_frets_9_to_12(
        self,
    ) -> None:
        arpeggio_pitches = [55, 59, 60, 59, 64, 59, 60, 59, 67, 59, 60, 59]
        raw_notes = [
            {
                "t": round(0.2 + i * 0.16, 3),
                "d": 0.15,
                "string": 3 if p == 55 else (4 if p in (59, 60) else 5),
                "fret": 0 if p in (55, 59, 64) else (1 if p == 60 else 3),
                "midi": p,
            }
            for i, p in enumerate(arpeggio_pitches)
        ]
        decoded = viterbi_decode_fretboard(raw_notes)
        expected_map = {
            55: (1, 10),
            59: (2, 9),
            60: (2, 10),
            64: (3, 9),
            67: (3, 12),
        }
        for n in decoded:
            assert (n["string"], n["fret"]) == expected_map[n["midi"]]

    def test_viterbi_decode_fretboard_prefers_warm_mid_high_box_and_sanitizes(
        self,
    ) -> None:
        notes = [
            {
                "t": 0.2,
                "d": 0.5,
                "string": 3,
                "fret": 0,
                "midi": 55,
                "h2_minus_h1_db": -1.2,
            },
            {
                "t": 0.4,
                "d": 0.5,
                "string": 4,
                "fret": 0,
                "midi": 59,
                "h2_minus_h1_db": -1.0,
            },
            {
                "t": 0.6,
                "d": 0.5,
                "string": 4,
                "fret": 1,
                "midi": 60,
                "h2_minus_h1_db": -1.1,
            },
            {
                "t": 0.8,
                "d": 0.5,
                "string": 5,
                "fret": 0,
                "midi": 64,
                "h2_minus_h1_db": -1.3,
            },
        ]
        decoded = viterbi_decode_fretboard(notes)
        assert len(decoded) == 4
        for n in decoded:
            assert STANDARD_OPEN_MIDI[n["string"]] + n["fret"] == n["midi"]
            assert n["fret"] >= 8

        overlapped = [
            {"t": 1.0, "d": 0.8, "string": 2, "fret": 5, "midi": 55},
            {"t": 1.3, "d": 0.5, "string": 2, "fret": 7, "midi": 57},
        ]
        clean = sanitize_same_string_intervals(overlapped)
        assert clean[0]["t"] + clean[0]["d"] < clean[1]["t"]

    def test_refine_lead_tab_end_to_end(self) -> None:
        sr = 22050
        audio = np.zeros(sr * 2, dtype=np.float32)
        _synth_note(audio, sr, 0.3, 0.3, 64, amp_h1=0.25, amp_h2=0.22)
        _synth_note(audio, sr, 0.7, 0.3, 67, amp_h1=0.25, amp_h2=0.22)

        raw = [
            {"t": 0.3, "d": 0.6, "string": 0, "fret": 0, "midi": 64},
            {"t": 0.7, "d": 0.3, "string": 5, "fret": 3, "midi": 67},
        ]
        refined, report = refine_lead_tab(raw, audio, sr, num_passes=2)
        assert report["pitch_repairs"] == 1
        assert report["num_passes"] == 2
        assert len(refined) == 2
        for n in refined:
            assert STANDARD_OPEN_MIDI[n["string"]] + n["fret"] == n["midi"]

    def test_separate_repeating_loop_and_lead_via_repet_sim(self) -> None:
        notes: list[dict[str, float | int]] = []
        for cycle in range(4):
            base_t = cycle * 4.0
            notes.append(
                {"t": base_t + 0.0, "d": 0.8, "string": 0, "fret": 0, "midi": 40}
            )
            notes.append(
                {"t": base_t + 0.0, "d": 0.8, "string": 2, "fret": 2, "midi": 52}
            )
            notes.append(
                {"t": base_t + 2.0, "d": 0.8, "string": 1, "fret": 5, "midi": 50}
            )
            notes.append(
                {"t": base_t + 2.0, "d": 0.8, "string": 2, "fret": 4, "midi": 54}
            )
            notes.append(
                {
                    "t": base_t + 0.5 + cycle * 0.25,
                    "d": 0.4,
                    "string": 5,
                    "fret": 3 + cycle * 2,
                    "midi": 67 + cycle * 2,
                }
            )

        lead_notes, loop_notes, rep = separate_repeating_loop_and_lead(notes)
        assert rep["loop_note_count"] >= 8
        assert rep["lead_note_count"] >= 4
        assert all(n["layer"] == "loop_accompaniment" for n in loop_notes)
        assert all(n["layer"] == "lead_foreground" for n in lead_notes)

    def test_estimate_note_inharmonicity_from_stretched_partials(self) -> None:
        sr = 44100
        dur = 0.25
        t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
        f0 = 196.0
        true_b = 0.0006
        sig = np.zeros_like(t)
        for n in range(1, 6):
            fn = float(n) * f0 * np.sqrt(1.0 + true_b * float(n * n))
            sig += (0.25 / float(n)) * np.sin(2.0 * np.pi * fn * t)
        est_b = estimate_note_inharmonicity(sig[np.newaxis, :], sr, f0)
        assert 0.00035 <= est_b <= 0.00095

    def test_stereo_pan_azimuth_and_phase_coherence_annotations(self) -> None:
        sr = 22050
        mono = np.zeros(sr, dtype=np.float32)
        _synth_note(mono, sr, 0.1, 0.3, 64, amp_h1=0.30, amp_h2=0.10)
        right_panned = np.stack([mono * 0.2, mono * 0.9], axis=-1)
        notes = [{"t": 0.1, "d": 0.3, "string": 5, "fret": 0, "midi": 64}]
        ann = annotate_note_acoustics(notes, right_panned, sr)
        assert ann[0]["pan_azimuth"] > 0.65
        assert ann[0]["stereo_coherence"] > 0.95

    def test_merge_multidetector_candidates_replaces_wrong_pitch_and_inserts(
        self,
    ) -> None:
        sr = 22050
        audio = np.zeros(sr * 3, dtype=np.float32)
        _synth_note(audio, sr, 0.5, 0.3, 55, amp_h1=0.32, amp_h2=0.18)
        _synth_note(audio, sr, 1.4, 0.3, 59, amp_h1=0.32, amp_h2=0.18)

        primary = [
            {"t": 0.5, "d": 0.3, "string": 2, "fret": 12, "midi": 62},
        ]
        aux = [
            (0.5, 0.8, 55, 0.85),
            (1.4, 1.7, 59, 0.85),
        ]
        merged, stats = merge_multidetector_candidates(primary, aux, audio, sr)
        assert stats["replaced_pitches"] == 1
        assert stats["inserted_notes"] == 1
        assert [n["midi"] for n in merged] == [55, 59]

    def test_merge_multidetector_candidates_preserves_audible_primary_note(
        self,
    ) -> None:
        sr = 22050
        audio = np.zeros(sr * 2, dtype=np.float32)
        _synth_note(audio, sr, 0.5, 0.3, 55, amp_h1=0.35, amp_h2=0.18)
        _synth_note(audio, sr, 0.5, 0.3, 59, amp_h1=0.06, amp_h2=0.03)

        primary = [
            {"t": 0.5, "d": 0.3, "string": 4, "fret": 0, "midi": 59},
        ]
        aux = [
            (0.5, 0.8, 55, 0.90),
        ]
        merged, stats = merge_multidetector_candidates(primary, aux, audio, sr)
        assert stats["replaced_pitches"] == 0
        assert [n["midi"] for n in merged] == [59]

    def test_open_string_glitch_suppression_and_retrigger_consolidation(
        self,
    ) -> None:
        phrase = [
            {"t": 1.0, "d": 0.3, "string": 5, "fret": 14, "midi": 78},
            {"t": 1.4, "d": 0.3, "string": 5, "fret": 15, "midi": 79},
            {"t": 1.8, "d": 0.3, "string": 5, "fret": 0, "midi": 64},
            {"t": 2.2, "d": 0.08, "string": 5, "fret": 17, "midi": 81},
            {
                "t": 2.29,
                "d": 0.3,
                "string": 5,
                "fret": 17,
                "midi": 81,
                "attack_rise_db": 0.4,
            },
        ]
        no_open, open_fixed = suppress_isolated_open_string_glitches(phrase)
        assert open_fixed == 1
        assert all(n["fret"] > 0 for n in no_open)

        consolidated, merged_count = consolidate_micro_retriggers(no_open)
        assert merged_count == 1
        assert len(consolidated) == 4

        anchors = generate_fret_hand_anchors(consolidated)
        assert len(anchors) >= 1
        assert anchors[0]["width"] == 4

        chord_notes = [
            {"t": 0.5, "d": 0.6, "string": 1, "fret": 7, "midi": 52},
            {"t": 0.5, "d": 0.6, "string": 2, "fret": 5, "midi": 55},
            {"t": 0.5, "d": 0.6, "string": 3, "fret": 7, "midi": 62},
        ]
        templates, shapes = detect_chord_shapes(chord_notes)
        assert len(templates) == 1
        assert len(shapes) == 1
        assert templates[0]["name"].startswith("E")

    def test_mid_neck_open_pedal_preserved_and_packet_stereo_power(
        self, tmp_path
    ) -> None:
        import importlib.util
        import json
        from pathlib import Path
        import soundfile as sf

        mid_neck_riff = [
            {"t": 1.0, "d": 0.25, "string": 1, "fret": 7, "midi": 52},
            {"t": 1.3, "d": 0.25, "string": 1, "fret": 5, "midi": 50},
            {"t": 1.6, "d": 0.25, "string": 0, "fret": 0, "midi": 40},
            {"t": 1.9, "d": 0.25, "string": 1, "fret": 7, "midi": 52},
        ]
        kept, fixed = suppress_isolated_open_string_glitches(mid_neck_riff)
        assert fixed == 0
        assert kept[2]["fret"] == 0

        sr = 22050
        mono = np.zeros(sr * 2, dtype=np.float32)
        _synth_note(mono, sr, 0.5, 0.4, 55, amp_h1=0.5, amp_h2=0.2)
        out_of_phase_stereo = np.stack([mono, -mono], axis=-1)
        wav_path = tmp_path / "out_of_phase.wav"
        sf.write(str(wav_path), out_of_phase_stereo, sr)

        packet_script = (
            Path(__file__).resolve().parents[2]
            / "skills"
            / "chart-guitar-passages"
            / "scripts"
            / "packet.py"
        )
        spec = importlib.util.spec_from_file_location("skill_packet", packet_script)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        out_dir = tmp_path / "pkt"
        module.packet(wav_path, 0.0, 2.0, 0.0, out_dir)
        evidence = json.loads((out_dir / "evidence.json").read_text(encoding="utf-8"))
        assert evidence["peak_dbfs"] > -12.0
        assert len(evidence["attacks"]) >= 1
        detected_pitches = {
            p for atk in evidence["attacks"] for p, _db in atk["peaks_midi_db"]
        }
        assert 55 in detected_pitches

    def test_black_space_pruning_protects_quiet_h2_fuzz_and_corroborated_notes(
        self,
    ) -> None:
        from src.ml.lead_tab_refiner import (
            prune_black_space_phantoms,
            recover_dual_consensus_notes,
        )

        sr = 22050
        audio = np.zeros(sr * 3, dtype=np.float32)
        _synth_note(audio, sr, 0.5, 0.35, 38, amp_h1=0.012, amp_h2=0.14)
        _synth_note(audio, sr, 1.5, 0.35, 55, amp_h1=0.15, amp_h2=0.06)

        open_drop_d = [38, 45, 50, 55, 59, 64]
        notes = [
            {"t": 0.5, "d": 0.3, "string": 0, "fret": 0, "midi": 38},
            {"t": 2.4, "d": 0.2, "string": 3, "fret": 2, "midi": 57},
        ]
        kept, dropped = prune_black_space_phantoms(
            notes, audio, sr, open_midi=open_drop_d
        )
        assert dropped == 1
        assert [n["midi"] for n in kept] == [38]

        kept_corr, dropped_corr = prune_black_space_phantoms(
            notes, audio, sr, open_midi=open_drop_d, corroborated_events=[(2.41, 57)]
        )
        assert dropped_corr == 0
        assert len(kept_corr) == 2

        secondary = [
            {"t": 1.5, "d": 0.3, "string": 3, "fret": 0, "midi": 55},
            {"t": 2.4, "d": 0.2, "string": 3, "fret": 2, "midi": 57},
        ]
        recovered, rec_count = recover_dual_consensus_notes(
            kept,
            secondary,
            [(1.51, 55), (2.41, 57)],
            audio,
            sr,
            open_midi=open_drop_d,
        )
        assert rec_count == 1
        assert [n["midi"] for n in recovered] == [38, 55]

    def test_viterbi_preserves_fast_pull_off_with_audiofret_priors(self) -> None:
        notes = [
            {
                "t": 1.000,
                "d": 0.018,
                "string": 5,
                "fret": 3,
                "midi": 67,
                "audiofret_probs": {"5,3": 0.98, "4,8": 0.02},
            },
            {
                "t": 1.019,
                "d": 0.250,
                "string": 5,
                "fret": 0,
                "midi": 64,
                "audiofret_probs": {"5,0": 0.99, "4,5": 0.01},
            },
        ]
        decoded = viterbi_decode_fretboard(notes)
        assert [(n["string"], n["fret"]) for n in decoded] == [(5, 3), (5, 0)]

    def test_detect_guitar_techniques_skips_high_neck_clean_palm_mute(self) -> None:
        from src.ml.lead_tab_refiner import detect_guitar_techniques

        sr = 22050
        audio = np.zeros(sr * 2, dtype=np.float32)
        _synth_note(audio, sr, 0.3, 0.12, 42, amp_h1=0.35, amp_h2=0.01)
        _synth_note(audio, sr, 1.0, 0.12, 62, amp_h1=0.35, amp_h2=0.01)

        notes = [
            {"t": 0.3, "d": 0.10, "string": 0, "fret": 2, "midi": 42},
            {"t": 1.0, "d": 0.10, "string": 2, "fret": 12, "midi": 62},
        ]
        tagged, counts = detect_guitar_techniques(notes, audio, sr)
        assert counts["palm_mute"] == 1
        assert "palm_mute" in (tagged[0].get("techniques") or [])
        assert "palm_mute" not in (tagged[1].get("techniques") or [])

    def test_pass2_local_box_anchor_overrides_outlier_audiofret_probs(self) -> None:
        sr = 22050
        audio = np.zeros(sr * 3, dtype=np.float32)
        for t0, p0 in ((0.2, 65), (0.5, 66), (0.8, 65), (1.1, 65), (1.4, 66)):
            _synth_note(audio, sr, t0, 0.2, p0, amp_h1=0.30, amp_h2=0.15)
        notes = [
            {
                "t": 0.2,
                "d": 0.2,
                "string": 3,
                "fret": 10,
                "midi": 65,
                "audiofret_probs": {"3,10": 0.99, "4,6": 0.01},
            },
            {
                "t": 0.5,
                "d": 0.2,
                "string": 3,
                "fret": 11,
                "midi": 66,
                "audiofret_probs": {"3,11": 0.99, "4,7": 0.01},
            },
            {
                "t": 0.8,
                "d": 0.2,
                "string": 5,
                "fret": 1,
                "midi": 65,
                "audiofret_probs": {"5,1": 0.99, "3,10": 0.01},
            },
            {
                "t": 1.1,
                "d": 0.2,
                "string": 3,
                "fret": 10,
                "midi": 65,
                "audiofret_probs": {"3,10": 0.99, "4,6": 0.01},
            },
            {
                "t": 1.4,
                "d": 0.2,
                "string": 3,
                "fret": 11,
                "midi": 66,
                "audiofret_probs": {"3,11": 0.99, "4,7": 0.01},
            },
        ]
        refined, _ = refine_lead_tab(notes, audio, sr, num_passes=2)
        assert [n["fret"] for n in refined] == [10, 11, 10, 10, 11]

    def test_pass2_reanchor_preserves_intact_open_plus_fretted_chord(self) -> None:
        sr = 22050
        audio = np.zeros(sr * 3, dtype=np.float32)
        for t_val, dur_val, m_val in (
            (0.2, 0.2, 67),
            (0.5, 0.2, 67),
            (1.0, 0.4, 52),
            (1.0, 0.4, 55),
            (1.0, 0.4, 59),
            (1.6, 0.2, 67),
        ):
            _synth_note(audio, sr, t_val, dur_val, m_val, amp_h1=0.25, amp_h2=0.20)
        notes = [
            {"t": 0.2, "d": 0.2, "string": 4, "fret": 8, "midi": 67},
            {"t": 0.5, "d": 0.2, "string": 4, "fret": 8, "midi": 67},
            {"t": 1.0, "d": 0.4, "string": 2, "fret": 2, "midi": 52},
            {"t": 1.0, "d": 0.4, "string": 3, "fret": 0, "midi": 55},
            {"t": 1.0, "d": 0.4, "string": 4, "fret": 0, "midi": 59},
            {"t": 1.6, "d": 0.2, "string": 4, "fret": 8, "midi": 67},
        ]
        refined, _ = refine_lead_tab(
            notes, audio, sr, num_passes=2, extract_lead_only=False
        )
        em_chord = [(n["string"], n["fret"]) for n in refined if n["t"] == 1.0]
        assert em_chord == [(2, 2), (3, 0), (4, 0)]

    def test_viterbi_rejects_crossed_string_high_plus_open_chord(self) -> None:
        notes = [
            {
                "t": 0.5,
                "d": 0.4,
                "string": 1,
                "fret": 7,
                "midi": 52,
                "audiofret_probs": {"1,7": 0.55, "2,2": 0.40},
            },
            {
                "t": 0.5,
                "d": 0.4,
                "string": 3,
                "fret": 0,
                "midi": 55,
                "audiofret_probs": {"3,0": 0.55, "2,5": 0.40},
            },
            {
                "t": 0.5,
                "d": 0.4,
                "string": 2,
                "fret": 9,
                "midi": 59,
                "audiofret_probs": {"2,9": 0.50, "3,4": 0.30, "4,0": 0.20},
            },
        ]
        decoded = viterbi_decode_fretboard(notes)
        by_string = sorted(decoded, key=lambda n: n["string"])
        pitches_by_string = [n["midi"] for n in by_string]
        assert pitches_by_string == sorted(pitches_by_string)
        assert [(n["string"], n["fret"]) for n in by_string] in (
            [(1, 7), (2, 5), (3, 4)],
            [(2, 2), (3, 0), (4, 0)],
        )

    def test_expected_string_inharmonicity_and_cqt_cache(self) -> None:
        """Expected inharmonicity increases with thicker strings and higher frets, and CQT cache hits."""
        assert expected_string_inharmonicity(0, 12) > expected_string_inharmonicity(
            5, 0
        )
        assert expected_string_inharmonicity(2, 12) > expected_string_inharmonicity(
            2, 2
        )

        sr = 22050
        audio = np.zeros(sr, dtype=np.float32)
        _synth_note(audio, sr, 0.1, 0.5, 64)
        db1, flux1, hop1 = compute_stereo_cqt_and_flux(audio, sr)
        db2, flux2, hop2 = compute_stereo_cqt_and_flux(audio, sr)
        assert db1 is db2
        assert flux1 is flux2
        assert hop1 == hop2

    def test_detect_guitar_techniques_suppresses_bend_when_upper_neighbor_active(
        self,
    ) -> None:
        """Overlapping upper-semitone notes should not false-trigger a string bend."""
        sr = 22050
        audio = np.zeros(int(1.2 * sr), dtype=np.float32)
        _synth_note(audio, sr, 0.10, 0.35, 64, amp_h1=0.30)
        _synth_note(audio, sr, 0.18, 0.25, 65, amp_h1=0.45)
        notes = [
            {"t": 0.10, "d": 0.35, "string": 4, "fret": 5, "midi": 64},
            {"t": 0.18, "d": 0.25, "string": 5, "fret": 1, "midi": 65},
        ]
        tagged, counts = detect_guitar_techniques(notes, audio, sr)
        assert counts["bend"] == 0
        assert "bend" not in tagged[0].get("techniques", [])

    def test_fuse_muscriptor_consensus_prunes_masked_fp_and_rescues_strong_gap(
        self,
    ) -> None:
        """MuScriptor consensus prunes deeply masked uncorroborated FPs and rescues strong gap attacks."""
        from src.ml.lead_tab_refiner import fuse_muscriptor_and_stage1_consensus

        sr = 22050
        audio = np.zeros(int(2.2 * sr), dtype=np.float32)
        _synth_note(audio, sr, 0.40, 0.35, 52, amp_h1=0.45, amp_h2=0.18)
        _synth_note(audio, sr, 1.30, 0.35, 64, amp_h1=0.45, amp_h2=0.20)

        primary = [
            {"t": 0.40, "d": 0.35, "string": 1, "fret": 7, "midi": 52},
            {"t": 0.40, "d": 0.35, "string": 3, "fret": 12, "midi": 67},
        ]
        ms_notes = [
            {"t": 0.40, "d": 0.35, "midi": 52},
            {"t": 1.30, "d": 0.35, "midi": 64},
        ]

        fused, stats, corr_events = fuse_muscriptor_and_stage1_consensus(
            primary, ms_notes, audio, sr
        )
        assert stats["agreed_notes"] == 1
        assert stats["pruned_uncorroborated_masked"] == 1
        assert stats["rescued_gap_notes"] == 1
        assert [n["midi"] for n in fused] == [52, 64]
        assert (0.4, 52) in corr_events
        assert (1.3, 64) in corr_events
