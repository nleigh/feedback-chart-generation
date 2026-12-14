"""Unit tests for note-activity-conditioned dual-guitar PIT separation (T-R26-6)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src.audio.dual_guitar_pit_separator import (
    PITCH_BIN_COUNT,
    DualGuitarSeparationReport,
    ScoreConditionedDualGuitarSeparator,
    align_priors_to_frames,
    build_synthetic_duet_mix,
    evaluate_dual_guitar_promotion,
    pit_l1_mixture_loss,
    project_estimates_onto_mixture,
    render_note_activity_priors,
    separate_dual_guitar_stem,
    torch_pit_mixture_loss,
)
from src.pipeline.contracts import AudioInput, StemSeparator

SR = 16000


def _tone(freq: float, dur: float = 1.0, amp: float = 0.3, sr: int = SR) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)


def _gated_tone(
    freq: float, sr: int = SR, dur: float = 1.0, amp: float = 0.3
) -> np.ndarray:
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float64) / float(sr)
    gate = ((t % 0.12) < 0.08).astype(np.float64)
    return (amp * gate * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)


def _tiny_model() -> ScoreConditionedDualGuitarSeparator:
    torch.manual_seed(0)
    return ScoreConditionedDualGuitarSeparator(hidden=8, bottleneck=8)


class TestPitMixtureLoss:
    def test_exact_formula_values_and_perm_selection(self) -> None:
        est = np.array([[1.0, 2.0], [3.0, 4.0]])
        tgt = np.array([[1.5, 2.5], [2.5, 3.5]])
        mix = np.array([4.0, 6.0])
        loss, perm = pit_l1_mixture_loss(est, tgt, mix)
        assert perm == 0
        assert loss == pytest.approx(0.8 * 2.0)
        mix_off = np.array([5.0, 6.0])
        loss_off, perm_off = pit_l1_mixture_loss(est, tgt, mix_off)
        assert perm_off == 0
        assert loss_off == pytest.approx(0.8 * 2.0 + 0.2 * 1.0)

    def test_permutation_invariance(self) -> None:
        rng = np.random.default_rng(3)
        est = rng.normal(size=(2, 64))
        tgt = rng.normal(size=(2, 64))
        mix = rng.normal(size=64)
        loss_a, perm_a = pit_l1_mixture_loss(est, tgt, mix)
        loss_b, perm_b = pit_l1_mixture_loss(est[::-1], tgt, mix)
        assert loss_a == pytest.approx(loss_b, abs=1e-12)
        assert perm_a != perm_b

    def test_shape_validation(self) -> None:
        with pytest.raises(ValueError, match="estimates"):
            pit_l1_mixture_loss(np.zeros(4), np.zeros(4), np.zeros(4))
        with pytest.raises(ValueError, match="targets"):
            pit_l1_mixture_loss(np.zeros((2, 4)), np.zeros((2, 5)), np.zeros(4))
        with pytest.raises(ValueError, match="mixture"):
            pit_l1_mixture_loss(np.zeros((2, 4)), np.zeros((2, 4)), np.zeros(5))

    def test_torch_mirror_matches_numpy(self) -> None:
        torch.manual_seed(1)
        est = torch.randn(2, 64, dtype=torch.float64)
        tgt = torch.randn(2, 64, dtype=torch.float64)
        mix = est.sum(dim=0) + 0.1 * torch.randn(64, dtype=torch.float64)
        loss_np, _ = pit_l1_mixture_loss(est.numpy(), tgt.numpy(), mix.numpy())
        loss_t = torch_pit_mixture_loss(
            est.unsqueeze(0), tgt.unsqueeze(0), mix.unsqueeze(0)
        )
        assert float(loss_t) == pytest.approx(loss_np, abs=1e-12)

    def test_torch_mirror_batch_and_gradient(self) -> None:
        torch.manual_seed(2)
        est = torch.randn(3, 2, 32, requires_grad=True)
        tgt = torch.randn(3, 2, 32)
        mix = tgt.sum(dim=1)
        loss = torch_pit_mixture_loss(est, tgt, mix)
        assert torch.isfinite(loss)
        loss.backward()
        assert est.grad is not None
        assert bool(torch.isfinite(est.grad).all())
        with pytest.raises(ValueError, match="estimates"):
            torch_pit_mixture_loss(
                torch.zeros(2, 32), torch.zeros(2, 32), torch.zeros(32)
            )
        with pytest.raises(ValueError, match="mixture"):
            torch_pit_mixture_loss(
                torch.zeros(2, 2, 8), torch.zeros(2, 2, 8), torch.zeros(2, 9)
            )


class TestMixtureProjection:
    def test_uniform_projection_is_exact(self) -> None:
        est = np.array([[0.6, 0.2], [0.1, 0.3]])
        mix = np.array([1.0, 1.0])
        assert np.max(np.abs(est.sum(axis=0) - mix)) > 0.1
        proj = project_estimates_onto_mixture(est, mix)
        assert np.max(np.abs(proj.sum(axis=0) - mix)) <= 1e-12
        assert proj[0, 0] == pytest.approx(0.75)
        assert proj[1, 1] == pytest.approx(0.55)

    def test_energy_projection_favors_loud_source(self) -> None:
        est = np.array([[0.2, 0.1], [0.5, 0.2]])
        mix = np.array([1.0, 0.6])
        proj = project_estimates_onto_mixture(est, mix, mode="energy")
        assert np.max(np.abs(proj.sum(axis=0) - mix)) <= 1e-12
        assert proj[1, 0] > proj[0, 0]
        assert proj[1, 0] == pytest.approx(0.71)

    def test_degenerate_energy_falls_back_to_uniform(self) -> None:
        est = np.zeros((2, 4))
        mix = np.array([0.4, -0.2, 0.1, 0.0])
        proj = project_estimates_onto_mixture(est, mix, mode="energy")
        assert np.allclose(proj[0], proj[1])
        assert np.max(np.abs(proj.sum(axis=0) - mix)) <= 1e-12

    def test_invalid_inputs_raise(self) -> None:
        with pytest.raises(ValueError, match="mode"):
            project_estimates_onto_mixture(np.zeros((2, 4)), np.zeros(4), mode="soft")
        with pytest.raises(ValueError, match="estimates"):
            project_estimates_onto_mixture(np.zeros(4), np.zeros(4))
        with pytest.raises(ValueError, match="mixture"):
            project_estimates_onto_mixture(np.zeros((2, 4)), np.zeros(3))


class TestActivityPriors:
    def test_render_shape_channels_and_values(self) -> None:
        lead = [{"start": 1.0, "duration": 0.5, "pitch": 60}]
        rhythm = [{"t": 0.0, "d": 1.0, "midi": 40}]
        priors = render_note_activity_priors(lead, rhythm, duration_sec=2.0, fps=10)
        assert priors.shape == (2, PITCH_BIN_COUNT, 20)
        assert priors.dtype == np.float32
        assert float(priors.min()) >= 0.0
        assert float(priors.max()) <= 1.0
        lead_row = priors[0, 60 - 21]
        assert lead_row.max() == pytest.approx(1.0)
        assert lead_row[5] == 0.0
        assert lead_row[10] == pytest.approx(1.0)
        assert lead_row[15] == 0.0
        assert priors[1, 40 - 21].max() == pytest.approx(1.0)
        assert priors[0, 40 - 21].max() == 0.0

    def test_render_skips_out_of_range_and_overlaps(self) -> None:
        notes = [
            {"start": 0.0, "duration": 0.2, "pitch": 200},
            {"start": 0.0, "duration": 0.2, "pitch": 16},
            {"start": 0.1, "duration": 0.2, "pitch": 50},
            {"duration": 0.2, "pitch": 50},
        ]
        priors = render_note_activity_priors(notes, [], duration_sec=1.0, fps=50)
        assert priors.shape == (2, PITCH_BIN_COUNT, 50)
        active = priors[0][priors[0] > 0]
        assert active.size > 0
        assert float(priors[0].max()) == pytest.approx(1.0)

    def test_render_validation(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            render_note_activity_priors([], [], duration_sec=0.0)
        with pytest.raises(ValueError, match="positive"):
            render_note_activity_priors([], [], duration_sec=1.0, fps=-1.0)

    def test_align_priors_to_frames(self) -> None:
        priors = np.zeros((2, 4, 10), dtype=np.float32)
        priors[0, 0, 5] = 1.0
        identity = align_priors_to_frames(priors, 10)
        assert np.array_equal(identity, priors)
        up = align_priors_to_frames(priors, 20)
        assert up.shape == (2, 4, 20)
        assert float(up[0, 0].max()) > 0.5
        with pytest.raises(ValueError, match="shape"):
            align_priors_to_frames(priors[0], 5)
        with pytest.raises(ValueError, match="positive"):
            align_priors_to_frames(priors, 0)


class TestScoreConditionedModel:
    def test_forward_shape_and_range(self) -> None:
        model = _tiny_model()
        mag = torch.rand(1, 33, 40)
        priors = torch.rand(1, 2, PITCH_BIN_COUNT, 40)
        with torch.no_grad():
            masks = model(mag, priors)
        assert masks.shape == (1, 2, 33, 40)
        assert bool(((masks >= 0.0) & (masks <= 1.0)).all())

    def test_conditioning_changes_output_and_none_is_zeros(self) -> None:
        model = _tiny_model()
        with torch.no_grad():
            model.conditioning.weight.fill_(1.0)
            model.conditioning.bias.zero_()
        mag = torch.rand(1, 17, 23)
        ones = torch.ones(1, 2, PITCH_BIN_COUNT, 23)
        zeros = torch.zeros(1, 2, PITCH_BIN_COUNT, 23)
        with torch.no_grad():
            masks_ones = model(mag, ones)
            masks_zeros = model(mag, zeros)
            masks_none = model(mag, None)
        assert not torch.allclose(masks_ones, masks_zeros)
        assert torch.equal(masks_none, masks_zeros)

    def test_validation_errors(self) -> None:
        model = _tiny_model()
        mag = torch.rand(1, 9, 11)
        with pytest.raises(ValueError, match="magnitude"):
            model(torch.rand(2, 3))
        with pytest.raises(ValueError, match="priors"):
            model(mag, torch.rand(1, 3, PITCH_BIN_COUNT, 11))
        with pytest.raises(ValueError, match="pitch bins"):
            model(mag, torch.rand(1, 2, 12, 11))
        with pytest.raises(ValueError, match="time axes"):
            model(mag, torch.rand(1, 2, PITCH_BIN_COUNT, 10))
        with pytest.raises(ValueError, match="positive"):
            ScoreConditionedDualGuitarSeparator(hidden=0)


class TestSeparateDualGuitarStem:
    def test_fallback_preserves_caller_fused_stem(self, tmp_path: Path) -> None:
        wav = tmp_path / "fused_guitar.wav"
        sf.write(str(wav), _tone(220.0), SR)
        before = wav.read_bytes()
        lead, rep = separate_dual_guitar_stem(
            wav,
            tmp_path / "out",
            checkpoint=tmp_path / "missing.pt",
        )
        assert lead == wav
        assert rep.mode_used == "bypass"
        assert rep.bypass_reason == "no_checkpoint"
        assert rep.rhythm_wav is None
        assert wav.read_bytes() == before
        assert not (tmp_path / "out").exists()

    def test_inference_with_checkpoint_and_priors(self, tmp_path: Path) -> None:
        torch.manual_seed(0)
        ckpt = tmp_path / "sep.pt"
        torch.save(ScoreConditionedDualGuitarSeparator().state_dict(), ckpt)
        wav = tmp_path / "guitar.wav"
        sf.write(str(wav), _tone(220.0), SR)
        priors = render_note_activity_priors(
            [{"start": 0.2, "duration": 0.3, "pitch": 60}],
            [{"start": 0.5, "duration": 0.3, "pitch": 45}],
            duration_sec=1.0,
        )
        lead, rep = separate_dual_guitar_stem(
            wav, tmp_path / "out", activity_priors=priors, checkpoint=ckpt
        )
        assert rep.mode_used == "score_conditioned_pit"
        assert rep.priors_used is True
        assert rep.checkpoint == str(ckpt)
        lead_sig, lead_sr = sf.read(str(lead), dtype="float32")
        rhythm_sig, rhythm_sr = sf.read(str(rep.rhythm_wav), dtype="float32")
        assert int(lead_sr) == SR and int(rhythm_sr) == SR
        assert lead_sig.size == SR and rhythm_sig.size == SR
        assert bool(np.isfinite(lead_sig).all() and np.isfinite(rhythm_sig).all())

    def test_in_memory_model_skips_checkpoint(self, tmp_path: Path) -> None:
        wav = tmp_path / "guitar.wav"
        sf.write(str(wav), _tone(330.0), SR)
        lead, rep = separate_dual_guitar_stem(
            wav,
            tmp_path / "out",
            model=_tiny_model(),
            checkpoint=tmp_path / "missing.pt",
        )
        assert rep.mode_used == "score_conditioned_pit"
        assert rep.checkpoint is None
        assert rep.priors_used is False
        assert Path(rep.lead_wav).is_file()

    def test_stereo_input_preserves_channels(self, tmp_path: Path) -> None:
        stereo = np.stack([_tone(220.0), _tone(330.0, amp=0.2)], axis=-1)
        wav = tmp_path / "stereo.wav"
        sf.write(str(wav), stereo, SR)
        lead, rep = separate_dual_guitar_stem(
            wav, tmp_path / "out", model=_tiny_model()
        )
        lead_sig, _ = sf.read(str(lead), dtype="float32")
        assert lead_sig.ndim == 2
        assert lead_sig.shape == (SR, 2)

    def test_too_short_bypasses(self, tmp_path: Path) -> None:
        wav = tmp_path / "short.wav"
        sf.write(str(wav), _tone(220.0, dur=100.0 / SR), SR)
        lead, rep = separate_dual_guitar_stem(
            wav, tmp_path / "out", model=_tiny_model()
        )
        assert lead == wav
        assert rep.bypass_reason == "too_short"

    def test_invalid_priors_raise(self, tmp_path: Path) -> None:
        wav = tmp_path / "guitar.wav"
        sf.write(str(wav), _tone(220.0), SR)
        with pytest.raises(ValueError, match="shape"):
            separate_dual_guitar_stem(
                wav,
                tmp_path / "out",
                activity_priors=np.zeros((3, PITCH_BIN_COUNT, 10)),
                model=_tiny_model(),
            )

    def test_missing_input_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            separate_dual_guitar_stem(
                tmp_path / "absent.wav", tmp_path / "out", model=_tiny_model()
            )


class TestSyntheticDuetMix:
    def test_mix_sums_gained_stems_and_manifest(self, tmp_path: Path) -> None:
        lead = tmp_path / "lead.wav"
        rhythm = tmp_path / "rhythm.wav"
        sf.write(str(lead), _tone(220.0, dur=0.5, amp=0.2), SR)
        sf.write(str(rhythm), _tone(330.0, dur=0.5, amp=0.15), SR)
        lead_out, rhythm_out, mix_out, manifest = build_synthetic_duet_mix(
            lead, rhythm, tmp_path / "duet", peak_normalize=False
        )
        l_sig, _ = sf.read(str(lead_out), dtype="float32")
        r_sig, _ = sf.read(str(rhythm_out), dtype="float32")
        m_sig, m_sr = sf.read(str(mix_out), dtype="float32")
        assert int(m_sr) == SR
        assert np.max(np.abs(m_sig - (l_sig + r_sig))) <= 2e-3
        assert manifest["sample_rate"] == SR
        assert (
            manifest["sha256"]["synthetic_mix.wav"]
            == hashlib.sha256(mix_out.read_bytes()).hexdigest()
        )
        assert set(manifest["sha256"]) == {
            "synthetic_lead.wav",
            "synthetic_rhythm.wav",
            "synthetic_mix.wav",
        }

    def test_peak_normalization_bounds_mixture(self, tmp_path: Path) -> None:
        lead = tmp_path / "lead.wav"
        rhythm = tmp_path / "rhythm.wav"
        sf.write(str(lead), _tone(220.0, dur=0.5, amp=0.8), SR)
        sf.write(str(rhythm), _tone(330.0, dur=0.5, amp=0.7), SR)
        _, _, mix_out, manifest = build_synthetic_duet_mix(
            lead, rhythm, tmp_path / "duet", lead_gain_db=6.0
        )
        m_sig, _ = sf.read(str(mix_out), dtype="float32")
        assert float(np.max(np.abs(m_sig))) <= 0.95 + 1e-3
        assert manifest["peak"] <= 0.95 + 1e-6

    def test_length_mismatch_pads_and_rate_mismatch_raises(
        self, tmp_path: Path
    ) -> None:
        lead = tmp_path / "lead.wav"
        rhythm = tmp_path / "rhythm.wav"
        sf.write(str(lead), _tone(220.0, dur=0.5), SR)
        sf.write(str(rhythm), _tone(330.0, dur=0.25), SR)
        lead_out, rhythm_out, mix_out, manifest = build_synthetic_duet_mix(
            lead, rhythm, tmp_path / "duet"
        )
        assert lead_out.stat().st_size == rhythm_out.stat().st_size
        assert manifest["duration_sec"] == pytest.approx(0.5, abs=0.01)
        other = tmp_path / "other.wav"
        sf.write(str(other), _tone(330.0, dur=0.5, amp=0.2, sr=22050), 22050)
        with pytest.raises(ValueError, match="sample rate"):
            build_synthetic_duet_mix(lead, other, tmp_path / "duet2")


class TestPromotionGate:
    def _stems(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        lead = _tone(440.0)
        rhythm = _tone(220.0, amp=0.2)
        pad = np.zeros(int(0.15 * SR), dtype=np.float32)
        lead = np.concatenate([pad, lead[pad.size :]])
        rhythm = np.concatenate([pad, rhythm[pad.size :]])
        return (
            {"lead": lead, "rhythm": rhythm},
            {"lead": lead.copy(), "rhythm": rhythm.copy()},
        )

    def test_identical_stems_pass_all_criteria(self) -> None:
        refs, cands = self._stems()
        report = evaluate_dual_guitar_promotion(refs, cands, sample_rate=SR)
        assert report["passed"] is True
        assert report["reasons"] == []
        assert report["criteria"]["sdr_without_collapse"]["lead_sdr_db"] == 120.0
        assert report["criteria"]["p_centre_onset_shift"]["passed"] is True

    def test_guitar2_collapse_detected(self) -> None:
        refs, _ = self._stems()
        cands = {"lead": refs["lead"], "rhythm": refs["lead"].copy()}
        report = evaluate_dual_guitar_promotion(refs, cands, sample_rate=SR)
        assert report["passed"] is False
        assert "guitar2_collapse" in report["reasons"]
        assert report["criteria"]["sdr_without_collapse"]["guitar2_collapse"] is True

    def test_register_cutoff_detected(self) -> None:
        high_tone = 0.15 * np.sin(2.0 * math.pi * 4000.0 * np.arange(SR) / SR).astype(
            np.float32
        )
        refs = {"lead": (_tone(440.0) + high_tone), "rhythm": _tone(220.0, amp=0.2)}
        cands = {"lead": _tone(440.0), "rhythm": refs["rhythm"].copy()}
        report = evaluate_dual_guitar_promotion(refs, cands, sample_rate=SR)
        assert report["passed"] is False
        assert "register_cutoff:lead.high" in report["reasons"]
        assert report["criteria"]["register_cutoff"]["retention"]["lead"]["high"] < 0.05

    def test_transient_shift_criterion_fails_on_delay(self) -> None:
        refs = {"lead": _gated_tone(440.0), "rhythm": _gated_tone(220.0, amp=0.2)}
        delay = int(0.03 * SR)
        delayed = np.roll(refs["lead"], delay)
        delayed[:delay] = 0.0
        cands = {"lead": delayed, "rhythm": refs["rhythm"].copy()}
        report = evaluate_dual_guitar_promotion(refs, cands, sample_rate=SR)
        assert report["criteria"]["p_centre_onset_shift"]["passed"] is False
        assert any(
            reason.startswith("p_centre_shift_exceeds") for reason in report["reasons"]
        )

    def test_fused_improvement_reported(self) -> None:
        refs, cands = self._stems()
        fused = refs["lead"] + refs["rhythm"]
        report = evaluate_dual_guitar_promotion(
            refs, cands, sample_rate=SR, fused_stem=fused
        )
        improvement = report["improvement_over_fused_db"]
        assert improvement is not None
        assert set(improvement) == {"lead", "rhythm"}

    def test_validation_errors(self) -> None:
        refs, cands = self._stems()
        with pytest.raises(ValueError, match="sample_rate"):
            evaluate_dual_guitar_promotion(refs, cands, sample_rate=0)
        with pytest.raises(ValueError, match="'rhythm'"):
            evaluate_dual_guitar_promotion(
                {"lead": refs["lead"]}, cands, sample_rate=SR
            )
        with pytest.raises(ValueError, match="lengths differ"):
            evaluate_dual_guitar_promotion(
                refs,
                {"lead": cands["lead"], "rhythm": cands["rhythm"][:100]},
                sample_rate=SR,
            )


class TestRegistryWiring:
    def test_registered_in_default_registry(self) -> None:
        from src.pipeline.registry import default_registry

        registry = default_registry()
        assert registry.contains("separator", "dual_guitar_pit")

    def test_resolve_conforms_to_separator_protocol(self) -> None:
        from src.pipeline.registry import default_registry

        separator = default_registry().resolve("separator", "dual_guitar_pit")
        assert isinstance(separator, StemSeparator)
        assert separator.name == "dual_guitar_pit"

    def test_readiness_tracks_checkpoint_presence(self, tmp_path, monkeypatch) -> None:
        import src.pipeline.builtin_plugins as plugins
        from src.pipeline.builtin_plugins import _has_dual_guitar_pit

        monkeypatch.setattr(plugins, "resolve_models_dir", lambda: tmp_path)
        assert _has_dual_guitar_pit() is False
        ckpt = tmp_path / "tart-finetuned" / "dual_guitar_pit_separator.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(_tiny_model().state_dict(), ckpt)
        assert _has_dual_guitar_pit() is True


class TestPipelineSeparatorStage:
    @staticmethod
    def _audio(tmp_path: Path) -> AudioInput:
        return AudioInput(
            source=tmp_path / "source.wav",
            mix=tmp_path / "mix.wav",
            sample_rate=44100,
            duration=1.0,
        )

    def test_no_roformer_returns_mix_unchanged(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import src.pipeline.stages.separation as stage

        monkeypatch.setattr(
            stage,
            "separate_guitar_stem_with_roformer_if_available",
            lambda mix, out: (None, {"backend": "unavailable"}),
        )
        bundle = stage.DualGuitarPitSeparator().separate(
            self._audio(tmp_path), tmp_path / "work"
        )
        assert bundle.guitar == tmp_path / "mix.wav"
        assert bundle.backend == "none"

    def test_bypass_preserves_fused_guitar_stem(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import src.pipeline.stages.separation as stage

        guitar = tmp_path / "guitar.wav"
        sf.write(str(guitar), _tone(220.0), SR)
        monkeypatch.setattr(
            stage,
            "separate_guitar_stem_with_roformer_if_available",
            lambda mix, out: (guitar, {}),
        )
        bundle = stage.DualGuitarPitSeparator().separate(
            self._audio(tmp_path), tmp_path / "work"
        )
        assert bundle.guitar == guitar
        assert bundle.backend == "dual_guitar_pit"
        assert bundle.stems == {}

    def test_success_bundle_exposes_lead_and_rhythm(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        import src.pipeline.stages.separation as stage

        guitar = tmp_path / "guitar.wav"
        sf.write(str(guitar), _tone(220.0), SR)
        report = DualGuitarSeparationReport(
            mode_used="score_conditioned_pit",
            lead_wav=str(tmp_path / "lead.wav"),
            rhythm_wav=str(tmp_path / "rhythm.wav"),
            checkpoint=None,
            priors_used=False,
            bypass_reason="",
            duration_sec=1.0,
            sample_rate=SR,
            mixture_rms_db=-20.0,
        )
        monkeypatch.setattr(
            stage,
            "separate_guitar_stem_with_roformer_if_available",
            lambda mix, out: (guitar, {}),
        )
        monkeypatch.setattr(
            stage,
            "separate_dual_guitar_stem",
            lambda g, o, **kwargs: (tmp_path / "lead.wav", report),
        )
        bundle = stage.DualGuitarPitSeparator().separate(
            self._audio(tmp_path), tmp_path / "work"
        )
        assert bundle.guitar == tmp_path / "lead.wav"
        assert bundle.backend == "dual_guitar_pit"
        assert bundle.stems == {
            "guitar_lead": tmp_path / "lead.wav",
            "guitar_rhythm": tmp_path / "rhythm.wav",
        }
