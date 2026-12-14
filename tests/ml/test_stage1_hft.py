"""Unit tests for the Sony hFT-Transformer Stage-1 drop-in backbone and pitch-shift aug."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from scripts.finetune_tart_stage1 import (
    BEGIN_NOTE,
    _stage1_loss,
    apply_pitch_shift_segment,
    build_stage1_segment_targets,
)
from src.ml.stage1_hft import (
    HFTConfig,
    HFTStage1Model,
    detect_stage1_arch,
    load_hft_stage1_weights,
)


def _tiny_hft_cfg() -> HFTConfig:
    return HFTConfig(
        sample_rate=16000,
        n_fft=512,
        win_length=512,
        hop_length=256,
        n_mels=32,
        margin_b=4,
        margin_f=4,
        n_frame=16,
        n_note=88,
        n_velocity=16,
        cnn_channel=2,
        cnn_kernel=3,
        hid_dim=32,
        pf_dim=64,
        enc_layers=1,
        dec_layers=2,
        enc_heads=4,
        dec_heads=4,
        dropout=0.0,
        frames_per_second=100,
    )


class TestStage1HFTBackbone:
    """Validate hFT-Transformer Stage-1 contract, weight loading, and training loss."""

    def test_forward_shapes_train_eval_and_loss_backward(self) -> None:
        cfg = _tiny_hft_cfg()
        model = HFTStage1Model(
            frames_per_second=100,
            classes_num=88,
            cfg=cfg,
            eval_half_stride=True,
            chunk_microbatch=2,
            gradient_checkpointing=True,
        )
        wav = torch.randn(2, 16000 * 2, dtype=torch.float32)

        model.train()
        out_train = model(wav)
        expected_frames = 201
        for key in (
            "reg_onset_output",
            "reg_offset_output",
            "frame_output",
            "velocity_output",
            "aux_reg_onset_output",
            "aux_reg_offset_output",
            "aux_frame_output",
            "aux_velocity_output",
        ):
            assert out_train[key].shape == (2, expected_frames, 88)
            assert torch.all(out_train[key] >= 0.0)
            assert torch.all(out_train[key] <= 1.0)

        targets = {
            "reg_onset_roll": torch.zeros(2, expected_frames, 88),
            "reg_offset_roll": torch.zeros(2, expected_frames, 88),
            "frame_roll": torch.zeros(2, expected_frames, 88),
            "velocity_roll": torch.full((2, expected_frames, 88), 80.0),
            "onset_roll": torch.zeros(2, expected_frames, 88),
            "mask_roll": torch.ones(2, expected_frames, 88),
        }
        targets["onset_roll"][:, 50, 30] = 1.0
        targets["reg_onset_roll"][:, 50, 30] = 1.0
        targets["frame_roll"][:, 50:70, 30] = 1.0
        targets["mask_roll"][:, 100:120, 20] = 0.0

        loss = _stage1_loss(out_train, targets, aux_loss_weight=0.5, focal_gamma=1.5)
        assert torch.isfinite(loss)
        loss.backward()
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )

        model.eval()
        with torch.no_grad():
            out_eval = model(wav)
        assert out_eval["reg_onset_output"].shape == (2, expected_frames, 88)
        assert out_eval["frame_output"].shape == (2, expected_frames, 88)

    def test_detect_stage1_arch_and_strict_weight_loading(self, tmp_path: Path) -> None:
        cfg = _tiny_hft_cfg()
        src = HFTStage1Model(cfg=cfg)
        bare_sd = src.hft.state_dict()
        full_sd = src.state_dict()

        assert (
            detect_stage1_arch({"arch": "hft_transformer", "model": {}})
            == "hft_transformer"
        )
        assert detect_stage1_arch({"arch": "kong_crnn", "model": {}}) == "kong_crnn"
        assert detect_stage1_arch({"model": bare_sd}) == "hft_transformer"
        assert detect_stage1_arch({"model": full_sd}) == "hft_transformer"
        assert (
            detect_stage1_arch({"model": {"frame_model.fc.weight": torch.zeros(1)}})
            == "kong_crnn"
        )

        bare_ckpt = tmp_path / "hft_bare.pt"
        torch.save({"arch": "hft_transformer", "model": bare_sd}, str(bare_ckpt))
        dst = HFTStage1Model(cfg=cfg)
        loaded_sd = load_hft_stage1_weights(dst, bare_ckpt)
        assert "hft.encoder_spec2midi.conv.weight" in loaded_sd
        assert torch.allclose(
            dst.hft.encoder_spec2midi.conv.weight,
            src.hft.encoder_spec2midi.conv.weight,
        )

        full_ckpt = tmp_path / "hft_full.pth"
        torch.save({"arch": "hft_transformer", "model": full_sd}, str(full_ckpt))
        dst2 = HFTStage1Model(cfg=cfg)
        load_hft_stage1_weights(dst2, full_ckpt)
        assert torch.allclose(
            dst2.hft.decoder_spec2midi.fc_onset_time.weight,
            src.hft.decoder_spec2midi.fc_onset_time.weight,
        )

    def test_apply_pitch_shift_segment_preserves_frequency_and_timing(self) -> None:
        sr = 16000
        dur_sec = 6.0
        t = np.arange(int(sr * dur_sec), dtype=np.float32) / float(sr)
        f0 = 440.0
        wav = np.sin(2.0 * np.pi * f0 * t).astype(np.float32)

        lead = [{"start": 2.0, "duration": 0.5, "pitch": 69}]
        vels = [96.0]
        rhythm = [{"start": 2.5, "duration": 0.4, "pitch": 45}]

        seg, s_lead, s_vels, s_rhythm = apply_pitch_shift_segment(
            wav,
            start_sample=sr,
            lead_notes=lead,
            lead_velocities=vels,
            rhythm_only_notes=rhythm,
            semitones=2,
            segment_samples=sr * 4,
            sample_rate=sr,
        )
        assert seg.shape == (sr * 4,)
        assert len(s_lead) == 1
        assert s_lead[0]["pitch"] == 71
        assert s_rhythm[0]["pitch"] == 47
        assert s_vels == [96.0]

        rate = 2.0 ** (2.0 / 12.0)
        assert np.isclose(s_lead[0]["start"], 1.0 + 1.0 / rate, atol=0.005)
        assert np.isclose(s_lead[0]["duration"], 0.5 / rate, atol=0.005)

        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / float(sr))
        peak_hz = float(freqs[int(np.argmax(spec))])
        expected_hz = f0 * rate
        assert abs(peak_hz - expected_hz) < 1.5

        targets = build_stage1_segment_targets(
            s_lead, s_vels, s_rhythm, start_time=1.0, segment_seconds=4.0
        )
        p71 = 71 - BEGIN_NOTE
        p47 = 47 - BEGIN_NOTE
        assert float(targets["reg_onset_roll"][:, p71].max()) > 0.9
        assert float(targets["mask_roll"][:, p47].min()) == 0.0
