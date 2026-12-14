"""Unit tests for TART (arXiv:2510.02597) pipeline enhancements 1-5."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf

from src.ml.biomechanical_decoder import (
    directional_physical_fret_distance,
    physical_fret_distance,
)
from src.ml.chart_arrangement_enhancer import (
    generate_dynamic_difficulty_levels,
    simplify_tab_for_beginners,
)
from src.ml.lead_tab_refiner import viterbi_decode_fretboard
from src.ml.neural_guitar_heads import (
    FEATURE_NAMES,
    FEATURE_NAMES_V2,
    SPECTRAL_FEATURE_NAMES,
    TECHNIQUE_CLASSES_V2,
    NeuralGuitarTechniqueHead,
    extract_note_spectral_cepstral_features,
    extract_note_technique_feature_vector,
    load_technique_head_if_available,
)
from src.ml.technique_detector import annotate_pre_viterbi_technique_cues
from src.training.trainers.audiofret import apply_synthetic_capo_augmentation
from src.training.trainers.stage1 import (
    _apply_guitar_waveform_aug,
    _convolve_zero_lag_ir,
    load_cabinet_irs,
)
from src.training.trainers.technique import (
    balance_rare_technique_classes,
    fit_mlp_technique_head,
)


class TestTechniqueConstrainedViterbi:
    """Verify pre-Viterbi acoustic bend and gliss/legato constraints."""

    def test_gliss_cue_prefers_same_string_and_bend_avoids_open_string(self) -> None:
        notes = [
            {"t": 0.0, "d": 0.20, "midi": 59, "string": 3, "fret": 4},
            {
                "t": 0.21,
                "d": 0.25,
                "midi": 61,
                "string": 4,
                "fret": 2,
                "_acoustic_gliss_from_pitch": 59,
            },
            {
                "t": 0.60,
                "d": 0.35,
                "midi": 55,
                "string": 3,
                "fret": 0,
                "_acoustic_bend": True,
            },
        ]
        decoded = viterbi_decode_fretboard(notes, preferred_fret_center=4.0)
        assert decoded[0]["string"] == decoded[1]["string"]
        assert decoded[1]["fret"] - decoded[0]["fret"] == 2
        assert decoded[2]["fret"] > 0

    def test_annotate_pre_viterbi_detects_synthetic_bend(self) -> None:
        sr = 22050
        dur = 0.8
        t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
        f0 = 440.0
        semitone_ramp = np.clip((t - 0.15) / 0.35, 0.0, 1.0) * 1.6
        inst_freq = f0 * (2.0 ** (semitone_ramp / 12.0))
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)
        wav = (0.35 * np.sin(phase)).astype(np.float32)

        notes = [{"t": 0.05, "d": 0.65, "midi": 69, "string": 5, "fret": 5}]
        annotated = annotate_pre_viterbi_technique_cues(notes, wav, sr)
        assert annotated[0].get("_acoustic_bend") is True
        assert float(annotated[0].get("_acoustic_bend_shift", 0.0)) >= 0.60


class TestTechniqueHeadV2AndBalancing:
    """Verify 26-D Bark/cepstral features, 10-class v2 head, and rare-class balancing."""

    def test_spectral_cepstral_features_shape_and_harmonic_node(self) -> None:
        sr = 22050
        t = np.arange(int(sr * 0.5), dtype=np.float32) / float(sr)
        wav = (0.3 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)

        f_node = extract_note_spectral_cepstral_features(wav, sr, 0.05, 0.35, fret=12)
        f_plain = extract_note_spectral_cepstral_features(wav, sr, 0.05, 0.35, fret=8)
        assert f_node.shape == (len(SPECTRAL_FEATURE_NAMES),)
        assert np.all(np.isfinite(f_node))
        assert f_node[8] == 1.0
        assert f_plain[8] == 0.0

        vec_v2 = extract_note_technique_feature_vector(
            string_idx=3,
            fret=12,
            duration=0.35,
            ndb=-18.0,
            flux_ratio=1.2,
            attack_rise_db=1.0,
            h1_db=-18.0,
            hf_db=-32.0,
            has_prev_same_string=False,
            gap_sec=0.25,
            df=0,
            prev_dur=0.2,
            gliss_bridge_rel_db=-20.0,
            bend_peak_shift=0.0,
            centroid_std=0.02,
            has_upper_semitone_neighbor=False,
            spectral_features=f_node,
        )
        assert vec_v2.shape == (len(FEATURE_NAMES_V2),)

    def test_v2_head_training_rare_balancing_and_v1_compat(
        self, tmp_path: Path
    ) -> None:
        rng = np.random.default_rng(7)
        x = rng.uniform(0.0, 1.0, size=(80, len(FEATURE_NAMES_V2))).astype(np.float32)
        y = np.zeros((80, len(TECHNIQUE_CLASSES_V2)), dtype=np.float32)
        x[:10, 24] = 1.0
        y[:10, 6] = 1.0
        x[10:20, 25] = 0.95
        y[10:20, 8] = 1.0

        xb, yb = balance_rare_technique_classes(
            x, y, min_positives_per_class=40, seed=7
        )
        assert int(np.sum(yb[:, 6] >= 0.5)) >= 40
        assert int(np.sum(yb[:, 8] >= 0.5)) >= 40

        head, _metrics = fit_mlp_technique_head(
            x,
            y,
            epochs=180,
            lr=0.04,
            seed=7,
            classes=TECHNIQUE_CLASSES_V2,
            feature_names=FEATURE_NAMES_V2,
            min_positives_per_class=40,
        )
        out_file = tmp_path / "technique_head_v2.json"
        out_file.write_text(json.dumps(head.to_dict()), encoding="utf-8")
        loaded = load_technique_head_if_available(out_file)
        assert isinstance(loaded, NeuralGuitarTechniqueHead)
        assert loaded.classes == TECHNIQUE_CLASSES_V2
        assert loaded.predict_proba(x[0])["harmonic"] > 0.60
        assert loaded.predict_proba(x[12])["fret_hand_mute"] > 0.60

        v1_head, _ = fit_mlp_technique_head(
            x[:, : len(FEATURE_NAMES)],
            y[:, :6],
            epochs=40,
            seed=7,
        )
        compat_probs = v1_head.predict_proba(x[0])
        assert len(compat_probs) == 6


class TestStage1AugsAndSyntheticCapo:
    """Verify zero-lag cabinet IR augs, physical fret spacing, and synthetic capo."""

    def test_zero_lag_cabinet_ir_preserves_impulse_alignment(
        self, tmp_path: Path
    ) -> None:
        ir = np.zeros(256, dtype=np.float32)
        ir[40] = 1.0
        ir[52] = -0.35
        sf.write(str(tmp_path / "cab.wav"), ir, 16000)

        irs = load_cabinet_irs(tmp_path, sample_rate=16000)
        assert len(irs) == 1

        wave = np.zeros(4096, dtype=np.float32)
        wave[1000] = 0.8
        convolved = _convolve_zero_lag_ir(wave, irs[0])
        assert abs(int(np.argmax(np.abs(convolved))) - 1000) <= 1

        rng = random.Random(123)
        aug = _apply_guitar_waveform_aug(wave, rng, ir_bank=irs, sample_rate=16000)
        assert aug.shape == wave.shape
        assert np.all(np.isfinite(aug))
        assert float(np.max(np.abs(aug))) <= 0.991

    def test_physical_fret_distance_and_asymmetry(self) -> None:
        low_span = physical_fret_distance(1, 5)
        high_span = physical_fret_distance(14, 18)
        assert low_span > high_span * 1.8

        up_shift = directional_physical_fret_distance(5, 9)
        down_shift = directional_physical_fret_distance(9, 5)
        assert up_shift < down_shift

    def test_synthetic_capo_augmentation_preserves_pitch_and_skips_open(self) -> None:
        fretted_notes = [
            {"start": 0.0, "duration": 0.2, "pitch": 62, "string": 3, "fret": 7},
            {"start": 0.3, "duration": 0.2, "pitch": 64, "string": 3, "fret": 9},
        ]
        shifted, syn_capo = apply_synthetic_capo_augmentation(
            fretted_notes, 0, random.Random(99), prob=1.0, max_capo=7
        )
        assert 1 <= syn_capo <= 7
        for orig, mod in zip(fretted_notes, shifted):
            assert mod["fret"] == orig["fret"] - syn_capo
            assert mod["pitch"] == orig["pitch"]

        open_notes = [
            {"start": 0.0, "duration": 0.2, "pitch": 55, "string": 3, "fret": 0},
            {"start": 0.3, "duration": 0.2, "pitch": 62, "string": 3, "fret": 7},
        ]
        unchanged, capo_out = apply_synthetic_capo_augmentation(
            open_notes, 0, random.Random(99), prob=1.0, max_capo=7
        )
        assert capo_out == 0
        assert unchanged == open_notes


class TestJumpAwareDDAndBeginnerSimplification:
    """Verify monotonic jump-aware DD selection and standalone beginner re-fretting."""

    def test_dd_levels_remain_monotonic_and_preserve_level5_fingerings(self) -> None:
        notes = [
            {"t": 0.0, "d": 0.25, "string": 2, "fret": 5, "midi": 55},
            {"t": 0.5, "d": 0.25, "string": 2, "fret": 7, "midi": 57},
            {"t": 1.0, "d": 0.25, "string": 0, "fret": 15, "midi": 55},
            {"t": 1.0, "d": 0.25, "string": 2, "fret": 5, "midi": 55},
            {"t": 1.5, "d": 0.25, "string": 2, "fret": 7, "midi": 57},
            {"t": 2.0, "d": 0.25, "string": 2, "fret": 5, "midi": 55},
        ]
        levels = generate_dynamic_difficulty_levels(notes)
        assert len(levels) == 5
        l1_keys = {(n["t"], n["string"], n["fret"]) for n in levels[0]["notes"]}
        l2_keys = {(n["t"], n["string"], n["fret"]) for n in levels[1]["notes"]}
        l5_keys = {(n["t"], n["string"], n["fret"]) for n in levels[4]["notes"]}
        assert l1_keys.issubset(l2_keys)
        assert l2_keys.issubset(l5_keys)
        assert (1.0, 2, 5) in l1_keys
        assert (1.0, 0, 15) not in l1_keys

    def test_simplify_tab_for_beginners_lowers_neck_and_preserves_pitch(self) -> None:
        high_neck = [
            {
                "t": 0.0,
                "d": 0.3,
                "string": 0,
                "fret": 12,
                "midi": 52,
                "techniques": ["vibrato"],
            },
            {
                "t": 0.4,
                "d": 0.3,
                "string": 1,
                "fret": 12,
                "midi": 57,
                "techniques": ["bend"],
                "bend_value": 1.0,
            },
            {"t": 0.8, "d": 0.3, "string": 2, "fret": 12, "midi": 62},
        ]
        simplified = simplify_tab_for_beginners(high_neck)
        assert len(simplified) == 3
        assert [n["midi"] for n in simplified] == [52, 57, 62]
        assert max(n["fret"] for n in simplified) <= 7
        assert all("bend" not in (n.get("techniques") or []) for n in simplified)
        assert all("vibrato" not in (n.get("techniques") or []) for n in simplified)


class TestBidirectionalOnsetReSnapping:
    """Verify Stefani et al. (2024) bidirectional local transient onset re-snapping."""

    def test_late_onset_snaps_backward_and_restores_attack_rise_db(self) -> None:
        from src.ml.tab_note_acoustics import annotate_note_acoustics

        sr = 22050
        t_axis = np.arange(sr, dtype=np.float32) / float(sr)
        audio = np.zeros((2, sr), dtype=np.float32)
        true_onset = 0.500
        i_true = int(round(true_onset * sr))
        env = np.exp(-6.0 * np.maximum(0.0, t_axis[i_true:] - true_onset))
        tone = (0.4 * env * np.sin(2.0 * np.pi * 220.0 * t_axis[i_true:])).astype(
            np.float32
        )
        audio[:, i_true:] = tone

        late_note = [{"t": 0.520, "d": 0.25, "string": 2, "fret": 2, "midi": 57}]
        unsnapped = annotate_note_acoustics(
            late_note, audio, sr, snap_to_transient=False
        )[0]
        snapped = annotate_note_acoustics(late_note, audio, sr, snap_to_transient=True)[
            0
        ]

        assert unsnapped["attack_rise_db"] < 2.0
        assert snapped["attack_rise_db"] > 15.0
        assert -24.0 <= snapped["onset_snap_ms"] <= -16.0

    def test_legato_flat_sustain_does_not_spuriously_snap(self) -> None:
        from src.ml.tab_note_acoustics import annotate_note_acoustics

        sr = 22050
        t_axis = np.arange(sr, dtype=np.float32) / float(sr)
        wave = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_axis)).astype(np.float32)
        audio = np.stack([wave, wave], axis=0)

        legato_note = [{"t": 0.500, "d": 0.25, "string": 2, "fret": 2, "midi": 57}]
        result = annotate_note_acoustics(
            legato_note, audio, sr, snap_to_transient=True
        )[0]
        assert result["onset_snap_ms"] == 0.0
        assert abs(result["attack_rise_db"]) < 1.0
