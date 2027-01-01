"""Tests for multi-resolution CQT and dual-channel stem fusion."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from src.audio.multimodal_stem_fusion import (
    DualStemFeatures,
    StemRoutingAudit,
    compute_multiresolution_cqt,
    detect_guitar_stem_misrouting,
    fuse_audio_stems,
    fuse_misrouted_guitar_stem_files,
    fuse_misrouted_guitar_stems,
    separate_repeating_background_audio,
)


def test_runner_identity_detects_local_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hash source and model catalog changes without importing the GPU package."""
    from src.audio import separator_worker

    package = tmp_path / "audio_separator"
    package.mkdir()
    origin = package / "__init__.py"
    origin.write_text("raise RuntimeError('must not import')")
    module = package / "separator.py"
    module.write_text("setting = 1")
    catalog = package / "models.json"
    catalog.write_text("{}")
    monkeypatch.setattr(
        separator_worker.util,
        "find_spec",
        lambda _: SimpleNamespace(origin=str(origin)),
    )
    monkeypatch.setattr(separator_worker.metadata, "version", lambda _: "fixed")
    before = separator_worker.runner_identity()
    module.write_text("setting = 2")
    changed = separator_worker.runner_identity()
    assert before["sources"] != changed["sources"]
    catalog.write_text('{"model": "replacement"}')
    assert changed["sources"] != separator_worker.runner_identity()["sources"]
    monkeypatch.setattr(separator_worker.util, "find_spec", lambda _: None)
    assert separator_worker.runner_identity() == {}


class TestMultimodalStemFusion:
    """Validate dual-channel stem stacking, shape alignment, and CQT feature generation."""

    def test_compute_multiresolution_cqt(self) -> None:
        sr = 22050
        audio = np.random.randn(sr * 2).astype(np.float32)

        fused, low, high = compute_multiresolution_cqt(audio, sample_rate=sr)
        assert fused.shape[0] == 168
        assert low.shape[0] == 39
        assert high.shape[0] == 168 - 39
        assert fused.shape[1] == low.shape[1]
        assert high.shape[1] > fused.shape[1]

    def test_compute_multiresolution_cqt_supports_configurable_hops(self) -> None:
        sr = 22050
        audio = np.random.randn(sr).astype(np.float32)

        fused, low, high = compute_multiresolution_cqt(
            audio,
            sample_rate=sr,
            hop_length=512,
            high_hop_length=128,
        )

        assert low.shape[1] == fused.shape[1]
        assert high.shape[1] > fused.shape[1] * 3

    def test_fuse_audio_stems_shape_and_channels(self) -> None:
        sr = 22050
        master = torch.randn(sr * 2)  # 2 seconds
        guitar = torch.randn(sr * 2)

        features = fuse_audio_stems(master, guitar, sample_rate=sr)
        assert isinstance(features, DualStemFeatures)
        assert features.fused_audio.shape == (2, sr * 2)
        assert float(torch.max(torch.abs(features.fused_audio))) <= 1.0
        assert features.cqt_spectrogram.shape[0] == 2
        assert features.cqt_spectrogram.shape[1] == 168
        assert float(features.cqt_spectrogram.sum()) != 0.0
        assert features.sample_rate == sr
        assert features.low_band_cqt is not None
        assert features.low_band_cqt.shape == (
            2,
            39,
            features.cqt_spectrogram.shape[-1],
        )
        assert features.high_band_cqt is not None
        assert features.high_band_cqt.shape[:2] == (2, 129)
        assert features.high_band_cqt.shape[-1] > features.cqt_spectrogram.shape[-1]

    def test_fuse_audio_stems_aligns_mismatched_durations(self) -> None:
        master = torch.randn(22050 * 3)  # 3 seconds
        guitar = torch.randn(22050 * 2)  # 2 seconds

        features = fuse_audio_stems(master, guitar)
        assert features.fused_audio.shape == (2, 22050 * 2)

    def test_detect_and_fuse_misrouted_clean_guitar_stems(self, tmp_path: Path) -> None:
        sr = 22050
        t = np.linspace(0.0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
        clean_guitar = 0.25 * np.sin(2.0 * np.pi * 329.63 * t)
        near_silent_guitar = 0.0005 * np.sin(2.0 * np.pi * 329.63 * t)
        other_stem = 0.04 * np.sin(2.0 * np.pi * 659.25 * t)

        stems = {
            "guitar": near_silent_guitar,
            "vocals": clean_guitar,
            "other": other_stem,
        }
        audit = detect_guitar_stem_misrouting(
            stems, sample_rate=sr, has_sung_lyrics=False
        )
        assert isinstance(audit, StemRoutingAudit)
        assert audit.fusion_applied is True
        assert audit.guitar_dropout_ratio >= 0.75
        assert audit.reason == "misrouted_clean_guitar_recovered"

        fused, _ = fuse_misrouted_guitar_stems(
            stems, sample_rate=sr, has_sung_lyrics=False
        )
        assert float(np.max(np.abs(fused))) > 0.20

        guitar_path = tmp_path / "guitar.wav"
        vocals_path = tmp_path / "vocals.wav"
        other_path = tmp_path / "other.wav"
        fused_out = tmp_path / "guitar_fused.wav"
        sf.write(str(guitar_path), near_silent_guitar, sr)
        sf.write(str(vocals_path), clean_guitar, sr)
        sf.write(str(other_path), other_stem, sr)

        chosen_path, file_audit = fuse_misrouted_guitar_stem_files(
            {
                "guitar": str(guitar_path),
                "vocals": str(vocals_path),
                "other": str(other_path),
            },
            str(fused_out),
            has_sung_lyrics=False,
        )
        assert file_audit.fusion_applied is True
        assert Path(chosen_path) == fused_out.resolve()
        assert fused_out.is_file()

    def test_healthy_guitar_stem_skips_fusion(self) -> None:
        sr = 22050
        t = np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32)
        healthy_guitar = 0.30 * np.sin(2.0 * np.pi * 220.0 * t)
        quiet_other = 0.02 * np.sin(2.0 * np.pi * 440.0 * t)
        stems = {"guitar": healthy_guitar, "vocals": quiet_other, "other": quiet_other}

        fused, audit = fuse_misrouted_guitar_stems(
            stems, sample_rate=sr, has_sung_lyrics=False
        )
        assert audit.fusion_applied is False
        assert audit.reason == "guitar_stem_healthy"
        assert np.allclose(fused, healthy_guitar)

    def test_separate_repeating_background_audio_repet_sim(self) -> None:
        sr = 22050
        t = np.linspace(0.0, 8.0, sr * 8, endpoint=False, dtype=np.float32)
        loop_bg = 0.20 * np.sin(2.0 * np.pi * 220.0 * t)
        solo_fg = np.zeros_like(t)
        s0, s1 = int(3.0 * sr), int(3.6 * sr)
        solo_fg[s0:s1] = 0.35 * np.sin(2.0 * np.pi * 880.0 * t[s0:s1])
        mix = loop_bg + solo_fg

        fg_est, bg_est = separate_repeating_background_audio(
            mix, sample_rate=sr, min_loop_lag_sec=1.5
        )
        assert fg_est.shape == mix.shape
        assert bg_est.shape == mix.shape
        solo_rms_fg = float(np.sqrt(np.mean(np.square(fg_est[s0:s1]))))
        idle_rms_fg = float(
            np.sqrt(np.mean(np.square(fg_est[int(1.0 * sr) : int(1.6 * sr)])))
        )
        assert solo_rms_fg > idle_rms_fg * 2.5

    def test_cancel_exact_hardware_loop_cancels_active_and_preserves_stopped_bridge(
        self,
    ) -> None:
        from src.audio.multimodal_stem_fusion import cancel_exact_hardware_loop

        sr = 22050
        period = 4.5
        n_p = int(round(period * sr))
        t_c = np.arange(n_p, dtype=np.float32) / sr
        loop_cycle = np.zeros(n_p, dtype=np.float32)
        for seg_idx, freq in enumerate((146.83, 220.0, 196.0, 233.08)):
            a = int(seg_idx * n_p / 4)
            b = int((seg_idx + 1) * n_p / 4)
            env = np.exp(-3.0 * np.linspace(0.0, 1.0, b - a, dtype=np.float32))
            loop_cycle[a:b] = 0.25 * env * np.sin(2.0 * np.pi * freq * t_c[a:b])

        mix = np.zeros(n_p * 4, dtype=np.float32)
        mix[0:n_p] = loop_cycle
        mix[n_p : 2 * n_p] = 0.95 * loop_cycle
        lead_s0, lead_s1 = n_p + int(2.0 * sr), n_p + int(3.0 * sr)
        t_lead = np.arange(lead_s1 - lead_s0, dtype=np.float32) / sr
        mix[lead_s0:lead_s1] += 0.35 * np.sin(2.0 * np.pi * 659.25 * t_lead)
        t_bridge = np.arange(n_p, dtype=np.float32) / sr
        mix[2 * n_p : 3 * n_p] = 0.30 * np.sin(2.0 * np.pi * 587.33 * t_bridge)
        mix[3 * n_p : 4 * n_p] = 0.95 * loop_cycle

        lead_out, _loop_out, rep = cancel_exact_hardware_loop(
            mix, sample_rate=sr, min_loop_sec=4.0, max_loop_sec=5.5
        )
        assert rep["loop_detected"] is True
        assert abs(float(rep["loop_period_sec"]) - period) < 0.05
        assert 1 in rep["active_loop_cycles"]
        assert 2 in rep["stopped_loop_cycles"]
        assert 3 in rep["active_loop_cycles"]

        c3_orig = float(np.sqrt(np.mean(np.square(mix[3 * n_p : 4 * n_p]))))
        c3_res = float(np.sqrt(np.mean(np.square(lead_out[3 * n_p : 4 * n_p]))))
        assert c3_res < c3_orig * 0.25
        bridge_res = float(np.sqrt(np.mean(np.square(lead_out[2 * n_p : 3 * n_p]))))
        assert bridge_res > 0.15

    def test_cancel_exact_hardware_loop_detects_stacked_multilayer_loop(self) -> None:
        from src.audio.multimodal_stem_fusion import cancel_exact_hardware_loop

        sr = 22050
        period = 4.5
        n_p = int(round(period * sr))
        t_c = np.arange(n_p, dtype=np.float32) / sr
        layer1 = np.zeros(n_p, dtype=np.float32)
        layer2 = np.zeros(n_p, dtype=np.float32)
        for idx, (f1, f2) in enumerate(
            ((174.61, 220.0), (196.0, 261.63), (220.0, 329.63), (164.81, 246.94))
        ):
            a = int(idx * n_p / 4)
            b = int((idx + 1) * n_p / 4)
            env = np.exp(-3.0 * np.linspace(0.0, 1.0, b - a, dtype=np.float32))
            layer1[a:b] = 0.18 * env * np.sin(2.0 * np.pi * f1 * t_c[a:b])
            layer2[a:b] = 0.28 * env * np.sin(2.0 * np.pi * f2 * t_c[a:b])

        full_bed = layer1 + layer2
        mix = np.zeros(n_p * 6, dtype=np.float32)
        mix[0:n_p] = layer1
        mix[n_p : 2 * n_p] = full_bed
        for k in range(2, 6):
            mix[k * n_p : (k + 1) * n_p] = full_bed
            s0 = k * n_p + int((0.5 + 0.6 * (k - 2)) * sr)
            s1 = s0 + int(0.4 * sr)
            t_s = np.arange(s1 - s0, dtype=np.float32) / sr
            mix[s0:s1] += 0.30 * np.sin(2.0 * np.pi * (659.25 + 40.0 * k) * t_s)

        lead_out, _loop_out, rep = cancel_exact_hardware_loop(
            mix, sample_rate=sr, min_loop_sec=4.0, max_loop_sec=5.5
        )
        assert rep["loop_detected"] is True
        assert rep["stacked_layers_detected"] is True
        assert 0 in rep["build_cycles"]
        assert 1 in rep["build_cycles"]
        c2_orig = float(np.sqrt(np.mean(np.square(mix[2 * n_p : 3 * n_p]))))
        c2_quiet = float(
            np.sqrt(np.mean(np.square(lead_out[2 * n_p + int(2.5 * sr) : 3 * n_p])))
        )
        assert c2_quiet < c2_orig * 0.20

    def test_roformer_stem_map_and_cached_discovery(
        self, tmp_path, monkeypatch
    ) -> None:
        from src.audio.multimodal_stem_fusion import (
            discover_roformer_guitar_checkpoint,
            separate_guitar_stem_with_roformer_if_available,
        )

        ckpt = tmp_path / "models" / "BS-Roformer-SW.ckpt"
        ckpt.parent.mkdir(parents=True)
        ckpt.write_bytes(b"ckpt")
        assert discover_roformer_guitar_checkpoint((tmp_path / "models",)) == ckpt

        mix_wav = tmp_path / "mix_44k.wav"
        import json
        import subprocess

        sf.write(mix_wav, np.zeros((441, 2)), 44100)
        calls = []

        def separate(command, **kwargs):
            calls.append(command)
            folder = Path(command[-1])
            names = []
            for stem in ("guitar", "drums", "bass", "vocals", "piano", "other"):
                name = f"clip_mix_({stem})_BS-Roformer-SW.wav"
                sf.write(folder / name, np.ones((441, 2)) * 0.2, 44100)
                names.append(name)
            (folder / "outputs.json").write_text(json.dumps(names))

        monkeypatch.setattr(subprocess, "run", separate)
        runtime = dict(
            package="fixture", sources="one", python="3.11", executable="test"
        )
        monkeypatch.setattr(
            subprocess, "check_output", lambda *a, **kw: json.dumps(runtime)
        )
        monkeypatch.setattr("src.config.get_env", lambda *_: "")
        out_dir = tmp_path / "roformer_stems"
        out_dir.mkdir()
        for stem in ("guitar", "drums", "bass", "vocals", "piano", "other"):
            (out_dir / f"clip_mix_({stem})_BS-Roformer-SW.wav").write_bytes(b"wav")

        guitar_wav, meta = separate_guitar_stem_with_roformer_if_available(
            mix_wav, out_dir, checkpoint_path=ckpt
        )
        assert guitar_wav is not None
        assert guitar_wav.name == "clip_mix_(guitar)_BS-Roformer-SW.wav"
        assert meta["backend"] == "bs_roformer"
        assert meta["cached"] is False
        _, meta = separate_guitar_stem_with_roformer_if_available(
            mix_wav, out_dir, checkpoint_path=ckpt
        )
        assert meta["cached"] is True
        guitar_wav.write_bytes(b"bad stem")
        _, again = separate_guitar_stem_with_roformer_if_available(
            mix_wav, out_dir, checkpoint_path=ckpt
        )
        assert not again["cached"]
        ckpt.write_bytes(b"new")
        separate_guitar_stem_with_roformer_if_available(
            mix_wav, out_dir, checkpoint_path=ckpt
        )
        assert len(calls) == 3
        runtime["sources"] = "two"
        _, changed = separate_guitar_stem_with_roformer_if_available(
            mix_wav, out_dir, checkpoint_path=ckpt
        )
        assert not changed["cached"]
        rewrap = tmp_path / "source.flac"
        sf.write(rewrap, np.zeros((441, 2)), 44100)
        _, reused = separate_guitar_stem_with_roformer_if_available(
            rewrap, out_dir, checkpoint_path=ckpt
        )
        assert reused["cached"] and len(calls) == 4
        receipt = out_dir / "separation.json"
        data = json.loads(receipt.read_bytes())
        data["files"]["drums"] = data["files"]["guitar"]
        receipt.write_text(json.dumps(data))
        _, rejected = separate_guitar_stem_with_roformer_if_available(
            rewrap, out_dir, checkpoint_path=ckpt
        )
        assert not rejected["cached"] and len(calls) == 5
        data = json.loads(receipt.read_bytes())
        data["source"]["file_sha256"] = "0" * 64
        receipt.write_text(json.dumps(data))
        _, rejected = separate_guitar_stem_with_roformer_if_available(
            rewrap, out_dir, checkpoint_path=ckpt
        )
        assert not rejected["cached"] and len(calls) == 6
        probes = iter([runtime, {**runtime, "sources": "three"}])
        monkeypatch.setattr(
            subprocess, "check_output", lambda *a, **kw: json.dumps(next(probes))
        )
        with pytest.raises(ValueError, match="separator changed"):
            separate_guitar_stem_with_roformer_if_available(
                rewrap, out_dir, checkpoint_path=ckpt
            )
        assert len(calls) == 6
        stems_map = meta["stems_map"]
        assert isinstance(stems_map, dict)
        assert set(stems_map.keys()) == {
            "guitar",
            "drums",
            "bass",
            "vocals",
            "piano",
            "other",
        }

    def test_solve_lag_fir_filter_matches_dense_lstsq_numerically(self) -> None:
        from src.audio.multimodal_stem_fusion import _solve_lag_fir_filter

        rng = np.random.default_rng(42)
        n = 4096
        half_taps = 24
        n_taps = 2 * half_taps + 1
        src = rng.standard_normal(n).astype(np.float32)
        true_h = np.exp(-0.15 * np.abs(np.arange(-half_taps, half_taps + 1)))
        tgt = (
            np.convolve(src, true_h, mode="same") + 0.05 * rng.standard_normal(n)
        ).astype(np.float32)
        reg_eye = 5e-4 * np.eye(n_taps, dtype=np.float64)

        fast_est = _solve_lag_fir_filter(src, tgt, half_taps, reg_eye)

        x_mat = np.zeros((n, n_taps), dtype=np.float64)
        for j, lag in enumerate(range(-half_taps, half_taps + 1)):
            if lag == 0:
                x_mat[:, j] = src
            elif lag > 0:
                x_mat[lag:, j] = src[:-lag]
            else:
                x_mat[:lag, j] = src[-lag:]
        r_xx = x_mat.T @ x_mat
        r_xy = x_mat.T @ tgt.astype(np.float64)
        scale = max(1e-8, float(np.trace(r_xx)) / float(n_taps))
        h_dense = np.linalg.solve(r_xx + scale * reg_eye, r_xy)
        dense_est = (x_mat @ h_dense).astype(np.float32)

        assert np.allclose(fast_est, dense_est, atol=1e-6)

    def test_cancel_exact_hardware_loop_does_not_mark_steady_state_bed_as_build_cycle(
        self,
    ) -> None:
        from src.audio.multimodal_stem_fusion import cancel_exact_hardware_loop

        sr = 22050
        period = 4.5
        n_p = int(round(period * sr))
        t_c = np.arange(n_p, dtype=np.float32) / sr
        rhythm = np.zeros(n_p, dtype=np.float32)
        bass = np.zeros(n_p, dtype=np.float32)
        for idx, (f1, f2) in enumerate(
            ((174.61, 87.31), (196.0, 98.0), (220.0, 110.0), (164.81, 82.41))
        ):
            a = int(idx * n_p / 4)
            b = int((idx + 1) * n_p / 4)
            env = np.exp(-3.0 * np.linspace(0.0, 1.0, b - a, dtype=np.float32))
            rhythm[a:b] = 0.22 * env * np.sin(2.0 * np.pi * f1 * t_c[a:b])
            bass[a:b] = 0.26 * env * np.sin(2.0 * np.pi * f2 * t_c[a:b])

        full_bed = rhythm + bass
        mix = np.zeros(n_p * 6, dtype=np.float32)
        mix[0:n_p] = rhythm
        mix[n_p : 2 * n_p] = full_bed
        mix[2 * n_p : 3 * n_p] = full_bed
        for k in range(3, 6):
            mix[k * n_p : (k + 1) * n_p] = full_bed
            s0 = k * n_p + int((0.5 + 0.6 * (k - 3)) * sr)
            s1 = s0 + int(0.4 * sr)
            t_s = np.arange(s1 - s0, dtype=np.float32) / sr
            mix[s0:s1] += 0.30 * np.sin(2.0 * np.pi * (659.25 + 30.0 * k) * t_s)

        lead_out, _loop_out, rep = cancel_exact_hardware_loop(
            mix, sample_rate=sr, min_loop_sec=4.0, max_loop_sec=5.5
        )
        assert rep["loop_detected"] is True
        assert rep["stacked_layers_detected"] is True
        assert rep["build_cycles"] == [0, 1]
        assert 2 in rep["active_loop_cycles"]
        c2_orig = float(np.sqrt(np.mean(np.square(mix[2 * n_p : 3 * n_p]))))
        c2_res = float(np.sqrt(np.mean(np.square(lead_out[2 * n_p : 3 * n_p]))))
        assert c2_res < c2_orig * 0.20
