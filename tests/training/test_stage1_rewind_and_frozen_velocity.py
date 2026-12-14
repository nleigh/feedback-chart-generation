"""T-R26-5 rewind curriculum, frozen velocity submodule, and strum head tests."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

from src.ml.chart_arrangement_enhancer import (
    apply_predicted_velocity_rules,
    build_rhythm_arrangement_notes,
)
from src.ml.strum_direction_head import (
    STRUM_CHANNELS,
    StrumDirectionHead,
    build_strum_triangle_targets,
    pool_strum_training_samples,
    strum_direction_loss,
)
from src.ml.tart_stage1 import KongStage1CRNN, freeze_velocity_submodule
from src.training.trainers.stage1 import (
    FROZEN_VELOCITY_OFFSET_WEIGHT,
    GuitarCorpusStage1Dataset,
    RewindStepRingBuffer,
    _masked_bce,
    _stage1_loss,
    apply_phase2_augment,
    apply_short_room_ir,
    make_short_room_ir,
    quantize_start_to_hop_grid,
    reference_velocities_uncalibrated,
    rewind_target_step,
    train_stage1,
)

SAMPLE_RATE = 16000


class _MiniKong(nn.Module):
    """Tiny stand-in exposing the Kong ``velocity_model`` attribute contract."""

    def __init__(self) -> None:
        super().__init__()
        self.frame_model = nn.Sequential(
            nn.Conv1d(4, 8, 3, padding=1),
            nn.BatchNorm1d(8),
            nn.ReLU(),
        )
        self.velocity_model = nn.Sequential(
            nn.Conv1d(4, 8, 3, padding=1),
            nn.BatchNorm1d(8),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "frame_output": self.frame_model(x).sigmoid(),
            "velocity_output": self.velocity_model(x).sigmoid(),
        }


def _state_snapshot(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in module.state_dict().items()}


class TestFreezeVelocitySubmodule:
    def test_mock_velocity_weights_and_bns_bitwise_frozen(self) -> None:
        torch.manual_seed(0)
        model = _MiniKong()
        frozen = freeze_velocity_submodule(model)
        assert frozen > 0
        assert all(not p.requires_grad for p in model.velocity_model.parameters())
        assert all(p.requires_grad for p in model.frame_model.parameters())

        velocity_before = _state_snapshot(model.velocity_model)
        frame_before = _state_snapshot(model.frame_model)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-2)
        wave = torch.randn(2, 4, 64)
        for _ in range(3):
            model.train()
            out = model(wave)
            loss = out["frame_output"].mean() + out["velocity_output"].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        for key, tensor in _state_snapshot(model.velocity_model).items():
            assert torch.equal(tensor, velocity_before[key]), key
        changed = any(
            not torch.equal(_state_snapshot(model.frame_model)[key], frame_before[key])
            for key in frame_before
        )
        assert changed

    def test_force_eval_survives_train_calls_and_freezes_bn_stats(self) -> None:
        torch.manual_seed(0)
        model = _MiniKong()
        freeze_velocity_submodule(model)
        velocity_bn = model.velocity_model[1]
        stats_before = _state_snapshot(velocity_bn)
        model.train()
        assert velocity_bn.training is True
        with torch.no_grad():
            model(torch.randn(2, 4, 128))
        assert velocity_bn.training is False
        after = _state_snapshot(velocity_bn)
        assert torch.equal(after["running_mean"], stats_before["running_mean"])
        assert torch.equal(after["running_var"], stats_before["running_var"])
        assert torch.equal(
            after["num_batches_tracked"], stats_before["num_batches_tracked"]
        )

    def test_rejects_model_without_velocity_submodule(self) -> None:
        with pytest.raises(ValueError, match="velocity_model"):
            freeze_velocity_submodule(nn.Linear(4, 4))

    def test_freeze_is_idempotent(self) -> None:
        torch.manual_seed(0)
        model = _MiniKong()
        first = freeze_velocity_submodule(model)
        hooks_after_first = len(model.velocity_model._forward_pre_hooks)
        second = freeze_velocity_submodule(model)
        assert first == second
        assert len(model.velocity_model._forward_pre_hooks) == hooks_after_first

    def test_real_kong_velocity_params_receive_no_grad(self) -> None:
        torch.manual_seed(0)
        model = KongStage1CRNN()
        frozen = freeze_velocity_submodule(model)
        assert frozen > 1_000_000
        velocity_before = _state_snapshot(model.velocity_model)
        wave = torch.randn(1, 1600)
        out = model(wave)
        loss = sum(value.mean() for value in out.values())
        loss.backward()
        for param in model.velocity_model.parameters():
            assert param.grad is None
        frame_grads = [
            p.grad for p in model.frame_model.parameters() if p.grad is not None
        ]
        assert frame_grads
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4
        )
        optimizer.step()
        for key, tensor in _state_snapshot(model.velocity_model).items():
            assert torch.equal(tensor, velocity_before[key]), key


class TestRewindRingBuffer:
    def test_rewind_target_step_arithmetic(self) -> None:
        assert rewind_target_step(2500, 2000) == 500
        assert rewind_target_step(100, 2000) == 0
        assert rewind_target_step(7, 3) == 4
        assert rewind_target_step(0, 0) == 0

    def test_selects_best_step_minus_rewind_steps_bitwise(self, tmp_path: Path) -> None:
        ring = RewindStepRingBuffer(tmp_path / "ring", capacity=10)
        for step in range(1, 11):
            ring.push(step, {"w": torch.full((4,), float(step))})
        best_step = 9
        rewind_steps = 3
        target = rewind_target_step(best_step, rewind_steps)
        assert target == 6
        state = ring.get(target)
        assert state is not None
        assert torch.equal(state["w"], torch.full((4,), 6.0))

    def test_capacity_evicts_oldest_and_reconstructs(self, tmp_path: Path) -> None:
        ring_dir = tmp_path / "ring"
        ring = RewindStepRingBuffer(ring_dir, capacity=5)
        for step in range(1, 9):
            ring.push(step, {"w": torch.full((2,), float(step))})
        assert ring.earliest_step() == 4
        assert ring.get(3) is None
        assert ring.get(4) is not None
        resumed = RewindStepRingBuffer(ring_dir, capacity=5)
        assert resumed.earliest_step() == 4
        assert resumed.get(8) is not None
        resumed.clear()
        assert resumed.earliest_step() is None
        assert resumed.get(8) is None

    def test_push_moves_tensors_to_cpu(self, tmp_path: Path) -> None:
        ring = RewindStepRingBuffer(tmp_path / "ring", capacity=4)
        ring.push(1, {"w": torch.arange(3, dtype=torch.float32)})
        state = ring.get(1)
        assert state is not None
        assert state["w"].device.type == "cpu"
        assert torch.equal(state["w"], torch.arange(3, dtype=torch.float32))


class TestStage1LossVelocityDrop:
    def _dicts(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        torch.manual_seed(1)
        outputs = {
            "reg_onset_output": torch.rand(2, 50, 88).sigmoid(),
            "reg_offset_output": torch.rand(2, 50, 88).sigmoid(),
            "frame_output": torch.rand(2, 50, 88).sigmoid(),
            "velocity_output": torch.rand(2, 50, 88).sigmoid(),
        }
        targets = {
            "reg_onset_roll": torch.randint(0, 2, (2, 50, 88)).float(),
            "reg_offset_roll": torch.randint(0, 2, (2, 50, 88)).float(),
            "frame_roll": torch.randint(0, 2, (2, 50, 88)).float(),
            "velocity_roll": torch.randint(0, 128, (2, 50, 88)).float(),
            "onset_roll": torch.randint(0, 2, (2, 50, 88)).float(),
            "mask_roll": torch.ones(2, 50, 88),
        }
        return outputs, targets

    def test_default_loss_formula_unchanged(self) -> None:
        outputs, targets = self._dicts()
        total = _stage1_loss(outputs, targets, aux_loss_weight=0.0)
        expected = (
            _masked_bce(
                outputs["reg_onset_output"],
                targets["reg_onset_roll"],
                targets["mask_roll"],
            )
            + _masked_bce(
                outputs["reg_offset_output"],
                targets["reg_offset_roll"],
                targets["mask_roll"],
            )
            + _masked_bce(
                outputs["frame_output"], targets["frame_roll"], targets["mask_roll"]
            )
            + 0.20
            * _masked_bce(
                outputs["velocity_output"],
                targets["velocity_roll"] / 128.0,
                targets["onset_roll"],
            )
        )
        assert torch.allclose(total, expected, atol=1e-6)

    def test_frozen_velocity_recipe_drops_vel_and_scales_offset(self) -> None:
        outputs, targets = self._dicts()
        total = _stage1_loss(
            outputs,
            targets,
            aux_loss_weight=0.0,
            velocity_supervised=False,
            offset_weight=FROZEN_VELOCITY_OFFSET_WEIGHT,
        )
        expected = (
            _masked_bce(
                outputs["reg_onset_output"],
                targets["reg_onset_roll"],
                targets["mask_roll"],
            )
            + FROZEN_VELOCITY_OFFSET_WEIGHT
            * _masked_bce(
                outputs["reg_offset_output"],
                targets["reg_offset_roll"],
                targets["mask_roll"],
            )
            + _masked_bce(
                outputs["frame_output"], targets["frame_roll"], targets["mask_roll"]
            )
        )
        assert torch.allclose(total, expected, atol=1e-6)

    def test_aux_path_drops_aux_velocity(self) -> None:
        outputs, targets = self._dicts()
        outputs["aux_reg_onset_output"] = outputs["reg_onset_output"]
        outputs["aux_reg_offset_output"] = outputs["reg_offset_output"]
        outputs["aux_frame_output"] = outputs["frame_output"]
        outputs["aux_velocity_output"] = outputs["velocity_output"]
        dropped = _stage1_loss(
            outputs,
            targets,
            aux_loss_weight=0.5,
            velocity_supervised=False,
            offset_weight=FROZEN_VELOCITY_OFFSET_WEIGHT,
        )
        del outputs["aux_velocity_output"]
        without_aux_vel = _stage1_loss(
            outputs,
            targets,
            aux_loss_weight=0.5,
            velocity_supervised=False,
            offset_weight=FROZEN_VELOCITY_OFFSET_WEIGHT,
        )
        assert torch.equal(dropped, without_aux_vel)


class TestReferenceVelocitiesUncalibrated:
    def _record(self, tmp_path: Path, notes: list[dict[str, Any]]) -> dict[str, Any]:
        ann = tmp_path / f"ann_{len(notes)}_{random.random()}.json"
        ann.write_text(json.dumps({"lead_notes": notes}), encoding="utf-8")
        return {"annotations": str(ann)}

    def test_constant_velocity_detected(self, tmp_path: Path) -> None:
        notes = [{"start": 0.5, "duration": 0.4, "pitch": 60, "velocity": 100}]
        assert reference_velocities_uncalibrated([self._record(tmp_path, notes)])

    def test_mixed_velocity_not_constant(self, tmp_path: Path) -> None:
        notes = [
            {"start": 0.5, "duration": 0.4, "pitch": 60, "velocity": 100},
            {"start": 1.5, "duration": 0.4, "pitch": 64, "velocity": 88},
        ]
        assert not reference_velocities_uncalibrated([self._record(tmp_path, notes)])

    def test_missing_velocity_means_audio_estimates(self, tmp_path: Path) -> None:
        notes = [{"start": 0.5, "duration": 0.4, "pitch": 60}]
        assert not reference_velocities_uncalibrated([self._record(tmp_path, notes)])

    def test_partial_velocity_field_not_constant(self, tmp_path: Path) -> None:
        notes = [
            {"start": 0.5, "duration": 0.4, "pitch": 60, "velocity": 100},
            {"start": 1.5, "duration": 0.4, "pitch": 64},
        ]
        assert not reference_velocities_uncalibrated([self._record(tmp_path, notes)])

    def test_empty_and_missing_records(self, tmp_path: Path) -> None:
        assert not reference_velocities_uncalibrated([self._record(tmp_path, [])])
        assert not reference_velocities_uncalibrated([{}])


class TestQuantizeStartToHopGrid:
    def test_snaps_to_nearest_grid_point(self) -> None:
        assert quantize_start_to_hop_grid(13.7, 35.0, 10.0) == 10.0
        assert quantize_start_to_hop_grid(16.0, 35.0, 10.0) == 20.0
        assert quantize_start_to_hop_grid(37.0, 35.0, 10.0) == 30.0
        assert quantize_start_to_hop_grid(5.0, 0.0, 10.0) == 0.0
        assert quantize_start_to_hop_grid(5.0, 5.0, 0.0) == 5.0


class TestWindowHopDataset:
    @staticmethod
    def _fixture(tmp_path: Path, seconds: float = 65.0) -> list[dict[str, Any]]:
        n_samples = int(seconds * SAMPLE_RATE)
        index = np.arange(n_samples, dtype=np.float64)
        wav = ((index // SAMPLE_RATE) / 100.0).astype(np.float32)
        wav_path = tmp_path / "song.wav"
        sf.write(wav_path, wav, SAMPLE_RATE)
        ann_path = tmp_path / "ann.json"
        ann_path.write_text(
            json.dumps(
                {
                    "lead_notes": [
                        {"start": 12.0, "duration": 0.5, "pitch": 69},
                        {"start": 40.0, "duration": 0.5, "pitch": 64},
                    ],
                    "rhythm_only_notes": [],
                }
            ),
            encoding="utf-8",
        )
        return [
            {
                "song_id": "song1",
                "guitar_16k": str(wav_path),
                "annotations": str(ann_path),
            }
        ]

    def test_default_dataset_keeps_10s_contract(self, tmp_path: Path) -> None:
        dataset = GuitarCorpusStage1Dataset(
            self._fixture(tmp_path), samples_per_epoch=2, seed=3
        )
        item = dataset[0]
        assert item["waveform"].shape == (10 * SAMPLE_RATE,)
        assert item["frame_roll"].shape == (1001, 88)

    def test_30s_window_targets_and_hop_grid_starts(self, tmp_path: Path) -> None:
        dataset = GuitarCorpusStage1Dataset(
            self._fixture(tmp_path),
            samples_per_epoch=4,
            seed=11,
            augment=False,
            window_sec=30.0,
            hop_sec=10.0,
        )
        for _ in range(4):
            item = dataset[0]
            assert item["waveform"].shape == (30 * SAMPLE_RATE,)
            assert item["frame_roll"].shape == (3001, 88)
            start_sec = int(round(float(item["waveform"][0]) * 100))
            assert start_sec % 10 == 0
            assert 0 <= start_sec <= 35

    def test_clean_profile_matches_uneaugmented(self, tmp_path: Path) -> None:
        records = self._fixture(tmp_path)
        clean = GuitarCorpusStage1Dataset(
            records,
            samples_per_epoch=2,
            augment=True,
            pitch_shift_semitones=6,
            pitch_shift_prob=1.0,
            seed=7,
            window_sec=30.0,
            hop_sec=10.0,
            augmentation_profile="clean",
        )
        plain = GuitarCorpusStage1Dataset(
            records,
            samples_per_epoch=2,
            augment=False,
            seed=7,
            window_sec=30.0,
            hop_sec=10.0,
        )
        item_clean = clean[0]
        item_plain = plain[0]
        assert torch.equal(item_clean["waveform"], item_plain["waveform"])
        assert torch.equal(item_clean["frame_roll"], item_plain["frame_roll"])

    def test_phase2_profile_augments_waveform(self, tmp_path: Path) -> None:
        records = self._fixture(tmp_path)
        phase2 = GuitarCorpusStage1Dataset(
            records,
            samples_per_epoch=2,
            augment=True,
            seed=7,
            window_sec=30.0,
            hop_sec=10.0,
            augmentation_profile="phase2_noise_ir",
        )
        plain = GuitarCorpusStage1Dataset(
            records,
            samples_per_epoch=2,
            augment=False,
            seed=7,
            window_sec=30.0,
            hop_sec=10.0,
        )
        wave_phase2 = phase2[0]["waveform"]
        wave_plain = plain[0]["waveform"]
        assert wave_phase2.shape == wave_plain.shape
        assert float(wave_phase2.abs().max()) <= 0.99 + 1e-6
        assert not torch.equal(wave_phase2, wave_plain)

    def test_invalid_profile_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="augmentation_profile"):
            GuitarCorpusStage1Dataset(
                self._fixture(tmp_path), augmentation_profile="nope"
            )


class TestPhase2Augmentations:
    def test_short_room_ir_is_normalized_and_seeded(self) -> None:
        ir_a = make_short_room_ir(random.Random(5))
        ir_b = make_short_room_ir(random.Random(5))
        assert ir_a.dtype == np.float32
        assert ir_a.size >= 64
        assert float(ir_a[0]) == 1.0
        assert float(np.max(np.abs(ir_a))) == pytest.approx(1.0, abs=1e-6)
        assert np.array_equal(ir_a, ir_b)

    def test_short_room_ir_decays(self) -> None:
        ir = make_short_room_ir(random.Random(9), rt60_sec=(0.2, 0.2))
        head_energy = float(np.sum(ir[: ir.size // 10] ** 2))
        tail_energy = float(np.sum(ir[-ir.size // 10 :] ** 2))
        assert tail_energy < head_energy

    def test_dry_mix_is_identity_and_wet_matches_rms(self) -> None:
        wave = np.sin(2.0 * math.pi * 440.0 * np.arange(16000) / 16000.0).astype(
            np.float32
        )
        ir = make_short_room_ir(random.Random(3))
        dry = apply_short_room_ir(wave, ir, 0.0)
        assert np.array_equal(dry, wave)
        wet = apply_short_room_ir(wave, ir, 1.0)
        dry_rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
        wet_rms = float(np.sqrt(np.mean(wet.astype(np.float64) ** 2)))
        assert wet_rms == pytest.approx(dry_rms, rel=1e-3)
        assert wet.size == wave.size

    def test_phase2_preserves_length_and_bounds(self) -> None:
        rng = random.Random(13)
        wave = np.asarray(
            [0.5 * rng.random() - 0.25 for _ in range(8000)], dtype=np.float32
        )
        out = apply_phase2_augment(wave, random.Random(13))
        assert out.shape == wave.shape
        assert out.dtype == np.float32
        assert float(np.max(np.abs(out))) <= 0.99 + 1e-6
        out_a = apply_phase2_augment(wave, random.Random(13))
        out_b = apply_phase2_augment(wave, random.Random(13))
        assert np.array_equal(out_a, out_b)
        out_other = apply_phase2_augment(wave, random.Random(99))
        assert not np.array_equal(out_a, out_other)


class TestPredictedVelocityRules:
    def test_accent_requires_velocity_and_prominence(self) -> None:
        notes = [
            {"t": 0.1, "velocity": 110, "local_prominence_db": 6.0},
            {"t": 0.2, "velocity": 110, "local_prominence_db": 5.9},
            {"t": 0.3, "velocity": 108, "local_prominence_db": 7.0},
            {"t": 0.4, "velocity": 107, "local_prominence_db": 9.0},
            {"t": 0.5, "velocity": 120},
        ]
        out = apply_predicted_velocity_rules(notes)
        assert out[0].get("accent") is True
        assert out[0]["salience_gain_db"] == 6.0
        assert "accent" not in out[1]
        assert out[2].get("accent") is True
        assert "accent" not in out[3]
        assert "accent" not in out[4]

    def test_ghost_suppression_needs_explicit_non_corroboration(self) -> None:
        notes = [
            {"t": 0.1, "velocity": 28, "corroborated": False},
            {"t": 0.2, "velocity": 20, "corroborated": True},
            {"t": 0.3, "velocity": 29, "corroborated": False},
            {"t": 0.4, "velocity": 15},
            {"t": 0.5},
        ]
        out = apply_predicted_velocity_rules(notes)
        assert len(out) == 4
        assert [n["t"] for n in out] == [0.2, 0.3, 0.4, 0.5]
        flagged = apply_predicted_velocity_rules(notes, drop_ghosts=False)
        assert len(flagged) == 5
        assert flagged[0].get("ghost_suppressed") is True
        assert "ghost_suppressed" not in flagged[1]

    def test_invalid_velocities_pass_through(self) -> None:
        notes = [
            {"t": 0.1, "velocity": 0},
            {"t": 0.2, "velocity": 200},
            {"t": 0.3, "velocity": "loud"},
            {"t": 0.4},
        ]
        out = apply_predicted_velocity_rules(notes)
        assert len(out) == 4
        assert out[3] == {"t": 0.4}

    def test_rhythm_arrangement_no_audio_is_conservative(self) -> None:
        notes = [
            {"t": 0.2, "d": 0.3, "string": 1, "fret": 9, "midi": 69, "velocity": 20},
            {"t": 0.8, "d": 0.3, "string": 2, "fret": 8, "midi": 68, "velocity": 115},
        ]
        out = build_rhythm_arrangement_notes(notes, np.zeros(0), SAMPLE_RATE)
        assert len(out) == 2
        assert {n["velocity"] for n in out} == {20, 115}

    def test_rhythm_arrangement_sine_smoke(self) -> None:
        t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        audio = (0.3 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
        notes = [
            {"t": 0.2, "d": 0.3, "string": 1, "fret": 9, "midi": 69, "velocity": 110},
            {"t": 0.6, "d": 0.3, "string": 1, "fret": 9, "midi": 69, "velocity": 20},
        ]
        out = build_rhythm_arrangement_notes(notes, audio, SAMPLE_RATE)
        assert len(out) >= 1
        assert all("velocity" in n for n in out)


class TestStrumDirectionHead:
    def test_triangle_targets_j5(self) -> None:
        targets = build_strum_triangle_targets(
            [{"time": 1.0, "direction": "down"}, {"time": 2.0, "direction": "up"}],
            300,
        )
        assert targets.shape == (300, 2)
        assert targets.dtype == np.float32
        assert targets[100, 0] == 1.0
        assert targets[99, 0] == pytest.approx(1.0 - 1.0 / 3.0)
        assert targets[98, 0] == pytest.approx(1.0 - 2.0 / 3.0)
        assert targets[97, 0] == 0.0
        assert targets[200, 1] == 1.0
        assert targets[100, 1] == 0.0

    def test_triangle_targets_clamp_and_ignore_unknown(self) -> None:
        targets = build_strum_triangle_targets(
            [
                {"time": 0.0, "direction": "down"},
                {"time": 0.5, "direction": "sideways"},
            ],
            10,
        )
        assert targets[0, 0] == 1.0
        assert targets[:, 0].sum() == pytest.approx(
            1.0 + (1.0 - 1.0 / 3.0) + (1.0 - 2.0 / 3.0), rel=1e-6
        )
        assert targets[:, 1].sum() == 0.0
        with pytest.raises(ValueError, match="frames_num"):
            build_strum_triangle_targets([], 0)
        with pytest.raises(ValueError, match="half_width"):
            build_strum_triangle_targets([], 10, half_width=-1)

    def test_head_forward_shape_and_range(self) -> None:
        torch.manual_seed(0)
        head = StrumDirectionHead(n_mels=64, hidden=32).eval()
        logmel = torch.randn(2, 64, 50)
        with torch.no_grad():
            out = head(logmel)
        assert out.shape == (2, 50, len(STRUM_CHANNELS))
        assert bool((out >= 0).all() and (out <= 1).all())
        with pytest.raises(ValueError, match="log-mel"):
            head(torch.randn(2, 32, 50))

    def test_loss_is_finite_and_masked(self) -> None:
        logits = torch.randn(2, 20, 2, requires_grad=True)
        targets = torch.zeros(2, 20, 2)
        targets[0, 5, 0] = 1.0
        loss = strum_direction_loss(logits, targets)
        assert torch.isfinite(loss)
        loss.backward()
        assert logits.grad is not None
        mask = torch.ones(2, 20)
        mask[1, :] = 0.0
        masked = strum_direction_loss(logits.detach(), targets, mask)
        assert torch.isfinite(masked)

    def test_pooling_covers_sources_and_shifts(self) -> None:
        sr = 16000
        audio = (0.4 * np.sin(2.0 * math.pi * 220.0 * np.arange(sr // 2) / sr)).astype(
            np.float32
        )
        strums = [{"time": 0.25, "direction": "down"}]
        synthetic = [{"audio": audio, "sr": sr, "strums": strums}]
        real = [{"audio": audio, "sr": sr, "strums": strums}]
        pooled = pool_strum_training_samples(synthetic, real, shift_prob=1.0, seed=2)
        assert len(pooled) == 4
        assert {r["source"] for r in pooled} == {"synthetic", "real"}
        shifts = {r["shift_semitones"] for r in pooled if r["shift_semitones"]}
        assert shifts and all(1 <= abs(s) <= 6 for s in shifts)
        assert all(r["strums"] == strums for r in pooled)
        unshifted = pool_strum_training_samples(synthetic, real, shift_prob=0.0)
        assert len(unshifted) == 2
        with pytest.raises(ValueError, match="shift_semitones"):
            pool_strum_training_samples(synthetic, real, shift_semitones=0)


class TestTrainerValidation:
    def test_rejects_bad_curriculum_and_window(self) -> None:
        with pytest.raises(ValueError, match="curriculum"):
            train_stage1(
                Path("nonexistent"),
                None,
                Path("out"),
                curriculum="cosine_warmrestart",
            )
        with pytest.raises(ValueError, match="hop_sec"):
            train_stage1(
                Path("nonexistent"),
                None,
                Path("out"),
                window_sec=10.0,
                hop_sec=30.0,
            )
        with pytest.raises(ValueError, match="positive"):
            train_stage1(
                Path("nonexistent"),
                None,
                Path("out"),
                window_sec=0.0,
            )
