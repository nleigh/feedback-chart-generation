"""Unit tests for SimCLR amp-tone conditioning of the hFT Stage-1 backbone (T-R26-7)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import src.ml.stage1_hft as stage1_hft_module
from src.ml.hft_tone_conditioning import (
    TONE_EMBEDDING_DIM,
    ToneConditionEncoder,
    ToneCrossAttention,
    crop_tone_window,
    normalize_to_dbfs,
    supervised_amp_contrastive_loss,
    validate_amp_rig_coverage,
)
from src.ml.stage1_hft import (
    HFTConfig,
    HFTStage1Model,
    ModelSpec2Midi,
    load_hft_stage1_weights,
)

SR = 16000


def _tiny_hft_cfg() -> HFTConfig:
    return HFTConfig(
        sample_rate=SR,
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


class TestNormalization:
    def test_peak_hits_target_dbfs(self) -> None:
        wav = torch.randn(3, SR) * 4.0
        out = normalize_to_dbfs(wav)
        target = 10.0 ** (-12.0 / 20.0)
        for row in range(3):
            assert float(out[row].abs().max()) == pytest.approx(target, rel=1e-5)

    def test_silence_unchanged_and_1d_supported(self) -> None:
        silent = torch.zeros(SR)
        assert torch.equal(normalize_to_dbfs(silent), silent)
        loud = torch.full((SR,), 0.5)
        out1d = normalize_to_dbfs(loud)
        assert float(out1d.abs().max()) == pytest.approx(
            10.0 ** (-12.0 / 20.0), rel=1e-5
        )

    def test_custom_target_and_validation(self) -> None:
        wav = torch.randn(2, 1000)
        out = normalize_to_dbfs(wav, target_dbfs=-6.0)
        assert float(out.abs().max()) == pytest.approx(10.0 ** (-6.0 / 20.0), rel=1e-5)
        with pytest.raises(ValueError, match="finite"):
            normalize_to_dbfs(wav, target_dbfs=math.inf)
        with pytest.raises(ValueError, match=r"\(B, n\)"):
            normalize_to_dbfs(torch.zeros(2, 2, 8))


class TestCropToneWindow:
    def test_long_input_center_cropped_to_max(self) -> None:
        wav = torch.arange(8 * SR, dtype=torch.float32)
        out = crop_tone_window(wav, SR)
        assert out.shape == (5 * SR,)
        assert torch.equal(
            out, wav[(8 * SR - 5 * SR) // 2 : (8 * SR - 5 * SR) // 2 + 5 * SR]
        )

    def test_short_input_padded_to_min(self) -> None:
        wav = torch.ones(SR)
        out = crop_tone_window(wav, SR)
        assert out.shape == (3 * SR,)
        assert torch.equal(out[:SR], wav)
        assert float(out[SR:].abs().max()) == 0.0

    def test_in_range_unchanged_and_offset_honored(self) -> None:
        wav = torch.arange(4 * SR, dtype=torch.float32)
        assert torch.equal(crop_tone_window(wav, SR), wav)
        long_wav = torch.arange(8 * SR, dtype=torch.float32)
        offset_out = crop_tone_window(long_wav, SR, offset_sec=2.0)
        assert torch.equal(offset_out, long_wav[2 * SR : 7 * SR])
        clipped = crop_tone_window(long_wav, SR, offset_sec=99.0)
        assert torch.equal(clipped, long_wav[3 * SR : 8 * SR])

    def test_batched_and_validation(self) -> None:
        wav = torch.randn(2, SR // 2)
        out = crop_tone_window(wav, SR)
        assert out.shape == (2, 3 * SR)
        with pytest.raises(ValueError, match="positive"):
            crop_tone_window(wav, 0)
        with pytest.raises(ValueError, match="positive"):
            crop_tone_window(wav, SR, min_sec=0.0)
        with pytest.raises(ValueError, match="max_sec"):
            crop_tone_window(wav, SR, min_sec=5.0, max_sec=3.0)


class TestAmpRigCoverage:
    def test_sufficient_rigs_pass(self) -> None:
        rigs = [f"rig_{i}" for i in range(64)]
        assert validate_amp_rig_coverage(rigs) == 64

    def test_few_rigs_raise_with_guidance(self) -> None:
        with pytest.raises(ValueError, match="64"):
            validate_amp_rig_coverage(["amp_a"] * 100 + ["amp_b"] * 5)
        with pytest.raises(ValueError, match="overfit worse than clean DI"):
            validate_amp_rig_coverage([])


class TestSupervisedContrastive:
    def _batch(self, n_rigs: int = 6, per_rig: int = 5) -> tuple[list[str], int]:
        amp_ids = [f"rig_{r}" for r in range(n_rigs) for _ in range(per_rig)]
        return amp_ids, n_rigs * per_rig

    def test_loss_finite_and_same_amp_attraction_improves(self) -> None:
        torch.manual_seed(0)
        amp_ids, n = self._batch()
        raw = torch.randn(n, 16, requires_grad=True)
        opt = torch.optim.Adam([raw], lr=0.1)
        first_loss = None
        for _ in range(80):
            loss = supervised_amp_contrastive_loss(raw, amp_ids, temperature=0.1)
            assert torch.isfinite(loss)
            if first_loss is None:
                first_loss = float(loss.detach())
            opt.zero_grad()
            loss.backward()
            opt.step()
        assert float(loss.detach()) < first_loss
        z = F.normalize(raw.detach(), dim=-1)
        same: list[float] = []
        diff: list[float] = []
        for i in range(n):
            for j in range(i + 1, n):
                value = float(z[i] @ z[j])
                (same if amp_ids[i] == amp_ids[j] else diff).append(value)
        assert sum(same) / len(same) > sum(diff) / len(diff) + 0.15

    def test_single_amp_and_pair_batches_return_zero(self) -> None:
        one_rig = supervised_amp_contrastive_loss(torch.randn(4, 8), ["a"] * 4)
        assert float(one_rig) == 0.0
        pair = supervised_amp_contrastive_loss(torch.randn(2, 8), ["a", "b"])
        assert float(pair) == 0.0

    def test_mixed_batch_masks_unusable_anchors(self) -> None:
        torch.manual_seed(1)
        loss = supervised_amp_contrastive_loss(
            torch.randn(3, 8, requires_grad=True), ["a", "a", "b"], temperature=0.2
        )
        assert torch.isfinite(loss)
        loss.backward()

    def test_validation(self) -> None:
        with pytest.raises(ValueError, match="temperature"):
            supervised_amp_contrastive_loss(
                torch.randn(4, 8), ["a"] * 4, temperature=0.0
            )
        with pytest.raises(ValueError, match="amp_ids"):
            supervised_amp_contrastive_loss(torch.randn(4, 8), ["a", "b"])


class TestToneConditionEncoder:
    def test_embedding_shape_and_unit_norm(self) -> None:
        encoder = ToneConditionEncoder(
            sample_rate=SR, n_mels=64, embed_dim=TONE_EMBEDDING_DIM
        )
        encoder.eval()
        with torch.no_grad():
            out = encoder(torch.randn(3, 2 * SR))
        assert out.shape == (3, TONE_EMBEDDING_DIM)
        norms = out.norm(dim=-1)
        assert torch.allclose(norms, torch.ones(3), atol=1e-5)

    def test_1d_input_and_gradient(self) -> None:
        encoder = ToneConditionEncoder(sample_rate=SR, n_mels=64)
        out = encoder(torch.randn(SR))
        assert out.shape == (1, TONE_EMBEDDING_DIM)
        out.sum().backward()
        assert encoder.projection.weight.grad is not None

    def test_validation(self) -> None:
        encoder = ToneConditionEncoder(sample_rate=SR)
        with pytest.raises(ValueError, match="empty"):
            encoder(torch.zeros(0))
        with pytest.raises(ValueError, match=r"\(B, n\)"):
            encoder(torch.zeros(2, 2, 8))
        with pytest.raises(ValueError, match="positive"):
            ToneConditionEncoder(embed_dim=0)


class TestToneCrossAttention:
    def test_zero_init_is_exact_identity(self) -> None:
        adapter = ToneCrossAttention(hid_dim=32, tone_dim=16).eval()
        x = torch.randn(2, 7, 32)
        tone = torch.randn(2, 16)
        with torch.no_grad():
            out = adapter(x, tone)
        assert torch.equal(out, x)

    def test_trained_adapter_modulates_output(self) -> None:
        torch.manual_seed(0)
        adapter = ToneCrossAttention(hid_dim=32, tone_dim=16)
        nn.init.normal_(adapter.fc_o.weight, std=0.05)
        x = torch.randn(2, 7, 32)
        tone_a = torch.randn(2, 16)
        tone_b = torch.randn(2, 16)
        with torch.no_grad():
            out_a = adapter(x, tone_a)
            out_b = adapter(x, tone_b)
        assert not torch.allclose(out_a, x)
        assert not torch.allclose(out_a, out_b)

    def test_validation(self) -> None:
        adapter = ToneCrossAttention(hid_dim=32, tone_dim=16)
        with pytest.raises(ValueError, match="batch"):
            adapter(torch.randn(2, 5, 32), torch.randn(3, 16))
        with pytest.raises(ValueError, match="tone_dim"):
            adapter(torch.randn(2, 5, 32), torch.randn(2, 8))
        with pytest.raises(ValueError, match="divisible"):
            ToneCrossAttention(hid_dim=30, n_heads=4)


class TestHFTToneInjection:
    def _model(self, **kwargs) -> HFTStage1Model:
        torch.manual_seed(0)
        return HFTStage1Model(cfg=_tiny_hft_cfg(), **kwargs)

    def test_no_tone_path_bit_identical_after_enabling(self) -> None:
        model = self._model()
        model.eval()
        wav = torch.randn(2, SR)
        with torch.no_grad():
            before = model(wav)["reg_onset_output"].clone()
        model.hft.encoder_spec2midi.enable_tone_conditioning(16)
        model.hft.decoder_spec2midi.enable_tone_conditioning(16)
        with torch.no_grad():
            after = model(wav)["reg_onset_output"]
        assert torch.equal(before, after)

    def test_zero_init_adapters_make_tone_identity_at_start(self) -> None:
        model = self._model(tone_conditioning=True, tone_dim=16)
        model.eval()
        wav = torch.randn(2, SR)
        tone = torch.randn(2, 16)
        with torch.no_grad():
            plain = model(wav, tone_embedding=torch.zeros(2, 16))[
                "reg_onset_output"
            ].clone()
            conditioned = model(wav, tone_embedding=tone)["reg_onset_output"]
        assert torch.equal(plain, conditioned)

    def test_trained_adapters_change_frequency_axis_output_only(self) -> None:
        model = self._model(tone_conditioning=True, tone_dim=16)
        with torch.no_grad():
            for adapters in (
                model.hft.encoder_spec2midi.tone_adapters,
                model.hft.decoder_spec2midi.tone_adapters,
            ):
                for adapter in adapters:
                    nn.init.normal_(adapter.fc_o.weight, std=0.05)
        model.eval()
        wav = torch.randn(2, SR)
        tone = torch.randn(2, 16)
        with torch.no_grad():
            plain = model(wav, tone_embedding=torch.zeros(2, 16))["reg_onset_output"]
            conditioned = model(wav, tone_embedding=tone)["reg_onset_output"]
        assert not torch.allclose(plain, conditioned, atol=1e-6)

    def test_stage2_temporal_blocks_unmodified(self) -> None:
        model = self._model()
        decoder = model.hft.decoder_spec2midi
        before_keys = set(decoder.layers_time.state_dict().keys())
        before_params = {
            k: v.clone() for k, v in decoder.layers_time.state_dict().items()
        }
        model.hft.encoder_spec2midi.enable_tone_conditioning(16)
        model.hft.decoder_spec2midi.enable_tone_conditioning(16)
        after_keys = set(decoder.layers_time.state_dict().keys())
        assert before_keys == after_keys
        assert not any("tone" in key for key in after_keys)
        for key in before_keys:
            assert torch.equal(
                before_params[key], decoder.layers_time.state_dict()[key]
            )
        assert len(decoder.tone_adapters) == 1 + len(decoder.layers_freq)

    def test_tone_without_enabling_raises(self) -> None:
        torch.manual_seed(0)
        model = ModelSpec2Midi(_tiny_hft_cfg())
        spec = torch.rand(2, 32, 4 + 16 + 4)
        with pytest.raises(ValueError, match="enable_tone_conditioning"):
            model(spec, tone=torch.randn(2, 16))

    def test_adapter_keys_added_and_core_preserved(self) -> None:
        plain = self._model()
        core_before = {k: v.clone() for k, v in plain.state_dict().items()}
        cond = self._model()
        cond.hft.encoder_spec2midi.enable_tone_conditioning(16)
        cond.hft.decoder_spec2midi.enable_tone_conditioning(16)
        added = set(cond.state_dict().keys()) - set(core_before.keys())
        assert added
        assert all("tone_adapters" in key for key in added)
        for key, value in core_before.items():
            assert torch.equal(cond.state_dict()[key], value)

    def test_strict_load_tolerates_only_missing_adapters(self, tmp_path: Path) -> None:
        plain = self._model()
        bare_sd = plain.hft.state_dict()
        ckpt = tmp_path / "sony_style.pt"
        torch.save({"arch": "hft_transformer", "model": bare_sd}, str(ckpt))
        cond = self._model()
        cond.hft.encoder_spec2midi.enable_tone_conditioning(16)
        cond.hft.decoder_spec2midi.enable_tone_conditioning(16)
        loaded = load_hft_stage1_weights(cond, ckpt, strict=False)
        assert "hft.encoder_spec2midi.conv.weight" in loaded
        assert torch.allclose(
            cond.hft.encoder_spec2midi.conv.weight,
            plain.hft.encoder_spec2midi.conv.weight,
        )
        adapter = cond.hft.encoder_spec2midi.tone_adapters[0]
        assert torch.count_nonzero(adapter.fc_o.weight) == 0
        with pytest.raises(RuntimeError):
            load_hft_stage1_weights(cond, ckpt, strict=True)

    def test_stage1_model_end_to_end_with_tone_encoder(self) -> None:
        model = self._model(tone_conditioning=True, tone_dim=16)
        assert model.tone_encoder is not None
        assert "tone_encoder.projection.weight" in model.state_dict()
        model.eval()
        wav = torch.randn(2, SR)
        with torch.no_grad():
            auto = model(wav)
            explicit = model(wav, tone_embedding=torch.randn(2, 16))
        assert auto["reg_onset_output"].shape == (2, 101, 88)
        assert explicit["frame_output"].shape == (2, 101, 88)

    def test_tone_embedding_without_conditioning_raises(self) -> None:
        model = self._model()
        with pytest.raises(ValueError, match="tone_conditioning"):
            model(torch.randn(1, SR), tone_embedding=torch.randn(1, TONE_EMBEDDING_DIM))

    def test_default_model_has_no_tone_modules(self) -> None:
        model = self._model()
        assert model.tone_encoder is None
        assert model.hft.encoder_spec2midi.tone_adapters is None
        assert not any("tone" in key for key in model.state_dict().keys())

    def test_input_normalize_dbfs_applied_in_forward(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[float] = []

        def fake_normalize(waveform: torch.Tensor, target_dbfs: float) -> torch.Tensor:
            calls.append(float(target_dbfs))
            return waveform

        monkeypatch.setattr(stage1_hft_module, "normalize_to_dbfs", fake_normalize)
        model = self._model(input_normalize_dbfs=-12.0)
        model.eval()
        with torch.no_grad():
            model(torch.randn(1, SR))
        assert calls == [-12.0]

    def test_train_backward_with_checkpointing_and_tone(self) -> None:
        model = self._model(tone_conditioning=True, tone_dim=16)
        model.train()
        out = model(torch.randn(2, SR))
        loss = out["reg_onset_output"].sum() + out["aux_frame_output"].sum()
        loss.backward()
        assert model.tone_encoder.projection.weight.grad is not None
        adapter = model.hft.encoder_spec2midi.tone_adapters[0]
        assert adapter.fc_q.weight.grad is not None
