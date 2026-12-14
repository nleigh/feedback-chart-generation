"""Unit tests for dedicated Lead-vs-Rhythm stereo azimuth separation and co-panned bleed recovery."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio.lead_rhythm_separator import (
    recover_copanned_guitar_bleed,
    separate_lead_rhythm_guitar_stem,
)


def _tone(sr: int, dur: float, freqs: list[float], amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    sig = np.zeros_like(t)
    for f in freqs:
        sig += (amp / max(1, len(freqs))) * np.sin(2.0 * np.pi * f * t)
    return sig.astype(np.float32)


class TestLeadRhythmSeparator:
    """Verify twin-guitar stereo isolation, centered bypass, and co-panned mask-flip recovery."""

    def test_separates_panned_twin_guitars_and_picks_lead_side(
        self, tmp_path: Path
    ) -> None:
        sr = 22050
        dur = 4.0
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float32) / float(sr)

        lead_mono = np.zeros(n, dtype=np.float32)
        melody_freqs = [523.25, 659.25, 783.99, 880.0, 587.33, 739.99, 987.77, 659.25]
        seg = n // len(melody_freqs)
        for i, f in enumerate(melody_freqs):
            sl = slice(i * seg, (i + 1) * seg)
            env = np.exp(-3.5 * np.linspace(0.0, 1.0, seg, dtype=np.float32))
            lead_mono[sl] = (
                0.30
                * env
                * (
                    np.sin(2.0 * np.pi * f * t[sl])
                    + 0.35 * np.sin(4.0 * np.pi * f * t[sl])
                )
            )

        rhythm_mono = _tone(sr, dur, [110.0, 164.81, 220.0], amp=0.40)

        left = 0.90 * lead_mono + 0.30 * rhythm_mono
        right = 0.25 * lead_mono + 0.95 * rhythm_mono
        stereo = np.stack([left, right], axis=-1).astype(np.float32)
        in_wav = tmp_path / "twin.wav"
        sf.write(str(in_wav), stereo, sr)

        lead_wav, rep = separate_lead_rhythm_guitar_stem(
            in_wav, tmp_path / "sep", mode="auto", role_model_path=None
        )
        assert rep.mode_used == "cross_spectral_twin"
        assert rep.selected_lead_side == "left"
        assert lead_wav.is_file()
        assert rep.rhythm_wav is not None and Path(rep.rhythm_wav).is_file()

        sep_lead, _ = sf.read(str(lead_wav), dtype="float32")
        spec_in = np.abs(np.fft.rfft(0.5 * (left + right)))
        spec_out = np.abs(np.fft.rfft(sep_lead))
        freqs = np.fft.rfftfreq(len(sep_lead), d=1.0 / sr)
        rhythm_band = (freqs >= 100.0) & (freqs <= 240.0)
        lead_band = (freqs >= 500.0) & (freqs <= 1100.0)
        ratio_in = float(np.sum(spec_in[lead_band] ** 2)) / (
            float(np.sum(spec_in[rhythm_band] ** 2)) + 1e-8
        )
        ratio_out = float(np.sum(spec_out[lead_band] ** 2)) / (
            float(np.sum(spec_out[rhythm_band] ** 2)) + 1e-8
        )
        assert ratio_out > ratio_in * 4.0

    def test_bypasses_centered_mono_guitar_cleanly(self, tmp_path: Path) -> None:
        sr = 22050
        mono = _tone(sr, 3.0, [220.0, 329.63, 440.0], amp=0.3)
        stereo = np.stack([mono, mono], axis=-1)
        in_wav = tmp_path / "centered.wav"
        sf.write(str(in_wav), stereo, sr)

        out_wav, rep = separate_lead_rhythm_guitar_stem(
            in_wav, tmp_path / "sep", mode="auto", role_model_path=None
        )
        assert out_wav == in_wav
        assert rep.mode_used == "bypass_centered_or_unison"
        assert rep.selected_lead_side == "center"

    def test_recovers_anticorrelated_copanned_piano_bleed(self, tmp_path: Path) -> None:
        sr = 22050
        dur = 4.0
        n = int(sr * dur)
        t = np.arange(n, dtype=np.float32) / float(sr)
        base = 0.30 * np.sin(2.0 * np.pi * 329.63 * t)
        gate = ((np.floor(t * 4.0).astype(int) % 2) == 0).astype(np.float32)

        g_mono = base * gate
        p_mono = base * (1.0 - gate)
        g_stereo = np.stack([g_mono * 1.0, g_mono * 0.5], axis=-1).astype(np.float32)
        p_stereo = np.stack([p_mono * 1.0, p_mono * 0.5], axis=-1).astype(np.float32)

        g_wav = tmp_path / "guitar.wav"
        p_wav = tmp_path / "piano.wav"
        sf.write(str(g_wav), g_stereo, sr)
        sf.write(str(p_wav), p_stereo, sr)

        fused_wav, fused_names = recover_copanned_guitar_bleed(
            {"guitar": str(g_wav), "piano": str(p_wav)},
            tmp_path / "fused.wav",
        )
        assert fused_names == ["piano"]
        assert fused_wav.is_file()
        fused_data, _ = sf.read(str(fused_wav), dtype="float32")
        assert (
            float(np.sqrt(np.mean(fused_data**2)))
            > float(np.sqrt(np.mean(g_stereo**2))) * 1.25
        )

    def test_score_lead_role_loads_all_learned_feature_keys(
        self, tmp_path: Path
    ) -> None:
        import json

        from src.audio.lead_rhythm_separator import score_lead_role

        model_file = tmp_path / "role.json"
        model_file.write_text(
            json.dumps(
                {
                    "weights": {
                        "hi_ratio": -0.2,
                        "centroid_khz": 0.5,
                        "pitch_std": 0.2,
                        "tonal_focus": -0.3,
                        "flux_cv": 0.1,
                    },
                    "means": {
                        "hi_ratio": 0.0,
                        "centroid_khz": 1.5,
                        "pitch_std": 5.0,
                        "tonal_focus": 0.5,
                        "flux_cv": 1.0,
                    },
                    "stds": {
                        "hi_ratio": 1.0,
                        "centroid_khz": 0.5,
                        "pitch_std": 2.0,
                        "tonal_focus": 0.1,
                        "flux_cv": 0.5,
                    },
                }
            ),
            encoding="utf-8",
        )
        bright_lead = {
            "hi_ratio": 0.6,
            "centroid_khz": 2.5,
            "pitch_std": 9.0,
            "tonal_focus": 0.4,
            "flux_cv": 1.5,
            "rms_db": -18.0,
        }
        dark_rhythm = {
            "hi_ratio": -0.5,
            "centroid_khz": 1.1,
            "pitch_std": 3.0,
            "tonal_focus": 0.7,
            "flux_cv": 0.6,
            "rms_db": -22.0,
        }
        assert score_lead_role(
            bright_lead, role_model_path=model_file
        ) > score_lead_role(dark_rhythm, role_model_path=model_file)

    def test_score_lead_role_enforces_monotonicity_against_static_rhythm_drone(
        self, tmp_path: Path
    ) -> None:
        import json

        from src.audio.lead_rhythm_separator import score_lead_role

        inverted_model = tmp_path / "inverted_role.json"
        inverted_model.write_text(
            json.dumps(
                {
                    "weights": {
                        "hi_ratio": 0.16,
                        "centroid_khz": 0.26,
                        "pitch_std": 0.22,
                        "tonal_focus": 0.35,
                        "flux_cv": -0.45,
                    },
                    "means": {
                        "hi_ratio": -0.15,
                        "centroid_khz": 1.74,
                        "pitch_std": 7.94,
                        "tonal_focus": 0.53,
                        "flux_cv": 1.11,
                    },
                    "stds": {
                        "hi_ratio": 0.78,
                        "centroid_khz": 0.54,
                        "pitch_std": 3.32,
                        "tonal_focus": 0.12,
                        "flux_cv": 0.67,
                    },
                }
            ),
            encoding="utf-8",
        )
        moving_lead = {
            "hi_ratio": 1.24,
            "centroid_khz": 1.55,
            "pitch_std": 8.29,
            "tonal_focus": 0.51,
            "flux_cv": 0.65,
            "rms_db": -21.9,
        }
        static_rhythm = {
            "hi_ratio": 1.16,
            "centroid_khz": 1.51,
            "pitch_std": 5.58,
            "tonal_focus": 0.76,
            "flux_cv": 0.56,
            "rms_db": -21.9,
        }
        assert score_lead_role(
            moving_lead, role_model_path=inverted_model
        ) > score_lead_role(static_rhythm, role_model_path=inverted_model)
