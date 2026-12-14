"""Attack dataset alignment, gradients, optional heads and strict provenance."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from src.ml import crnn_transcriber as model
from src.models.checkpoint_state import checkpoint_attack_enabled, load_checkpoint_state
from src.training import augmentation, trainer as training
from src.training.attack_loss import note_attack_loss, validate_attack_policy
from src.training.label_generator import create_binary_targets


class TinyAttackHeads(nn.Module):
    """Independent coordinate parameters expose the real trainer's gradients."""

    def __init__(self, **kwargs):
        super().__init__()
        self.start = nn.Parameter(torch.zeros(1, 4, 6))
        self.fret = nn.Parameter(torch.zeros(1, 4, 6, 22))
        self.attack = nn.Parameter(torch.zeros(1, 4, 6, 20))
        self.release_head_enabled = kwargs.get("release_head_enabled", False)
        if self.release_head_enabled:
            self.release = nn.Parameter(torch.zeros(1, 4, 6))

    def forward(self, x):
        frames = x.shape[-1]
        outputs = (self.start[:, :frames], self.fret[:, :frames])
        if self.release_head_enabled:
            outputs += (self.release[:, :frames],)
        return outputs + (self.attack[:, :frames],)


@pytest.fixture
def attack_dataset(tmp_path):
    """Retain repeated/colliding starts, sustained notes, unisons and a short tail."""
    hop = 512 / 22050
    notes = [
        {"t": 0, "d": 4 * hop, "string": 0, "fret": 5},
        {"t": 2 * hop, "d": hop, "string": 0, "fret": 5},
        {"t": 2 * hop, "d": hop, "string": 0, "fret": 7},
        {"t": 2 * hop, "d": hop, "string": 1, "fret": 0},
        {"t": 4 * hop, "d": hop, "string": 2, "fret": 3},
    ]
    path = tmp_path / "corpus.h5"
    with h5py.File(path, "w") as corpus:
        for name in ("admitted", "reserved"):
            corpus.create_dataset(
                f"features/{name}", data=np.full((5, 168), -40, dtype=np.float32)
            )
            labels = corpus.create_dataset(
                f"labels/{name}", data=create_binary_targets(notes, 5, hop)
            )
            labels.attrs["reference_notes"] = json.dumps(notes)
    return path


class TestAttackTraining:
    """Exercise actual dataset-to-loss behavior and compatibility gates."""

    def dataset(self, path, **kwargs):
        """Select only the admitted recording and keep complete unpadded windows."""
        return augmentation.CRNNDataset(
            str(path),
            sequence_length=4,
            stride=4,
            dataset_names={"admitted"},
            auxiliary_role="note_start",
            include_attack_targets=True,
            augment=False,
            balance=False,
            complete_coverage=True,
            **kwargs,
        )

    def module(self, monkeypatch, **kwargs):
        """Use the real trainer with independent learnable coordinate outputs."""
        monkeypatch.setattr(training, "GuitarTabCRNN", TinyAttackHeads)
        module = training.CRNNLightningModule(
            compile_model=False,
            auxiliary_role="note_start",
            auxiliary_positive_weight=43,
            attack_loss_weight=0.25,
            attack_positive_weight=7,
            **kwargs,
        )
        monkeypatch.setattr(module, "log", lambda *args, **kwargs: None)
        return module

    def test_dataset_to_gradient_and_tail(self, attack_dataset, monkeypatch):
        original = h5py.Dataset.__getitem__

        def guarded(dataset, key):
            assert "reserved" not in dataset.name
            return original(dataset, key)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", guarded)
        dataset = self.dataset(attack_dataset)
        first, tail = dataset[0], dataset[1]
        assert len(first) == len(tail) == 4
        assert first[-1].shape == (4, 6, 20)
        assert tail[-1].shape == (1, 6, 20)
        assert torch.nonzero(first[-1]).tolist() == [
            [0, 0, 5],
            [2, 0, 5],
            [2, 0, 7],
            [2, 1, 0],
        ]
        assert torch.nonzero(tail[-1]).tolist() == [[0, 2, 3]]
        assert first[1][1, 0, 5] == 1 and first[-1][1, 0, 5] == 0
        module = self.module(monkeypatch, onset_loss_weight=0, fret_loss_weight=0)
        batch = tuple(t.unsqueeze(0) for t in first)
        module.training_step(batch, 0).backward()
        gradient = module.crnn.attack.grad
        expected = torch.where(batch[-1].bool(), -7.0, 1.0) * (
            0.25 * 0.5 / batch[-1].numel()
        )
        torch.testing.assert_close(gradient, expected)
        assert module.crnn.start.grad.abs().sum() == 0
        assert module.crnn.fret.grad.abs().sum() == 0
        assert gradient[0, 2, 0, 7] < 0
        assert gradient[0, 2, 0, 6] > 0
        assert gradient[0, 1, 0, 5] > 0
        assert (
            dataset.attack_target_report["arrangements"]["admitted"][
                "different_fret_collision_groups"
            ]
            == 1
        )

    def test_pitch_shift_moves_both_targets_without_clipping(
        self, attack_dataset, monkeypatch
    ):
        dataset = augmentation.CRNNDataset(
            str(attack_dataset),
            sequence_length=4,
            stride=4,
            dataset_names={"admitted"},
            auxiliary_role="note_start",
            include_attack_targets=True,
            augment=True,
            balance=False,
        )
        monkeypatch.setattr(augmentation.random, "randint", lambda low, high: high)
        monkeypatch.setattr(augmentation, "apply_spec_augment", lambda x: x)
        features, occupancy, starts, attacks = dataset[0]
        assert torch.nonzero(attacks).tolist() == [
            [0, 0, 9],
            [2, 0, 9],
            [2, 0, 11],
            [2, 1, 4],
        ]
        assert occupancy[1, 0, 9] == 1 and attacks[1, 0, 9] == 0
        assert starts[2, 0] == 1 and starts[2, 1] == 1
        assert torch.all(features[:, :8] == augmentation.CQT_FLOOR_DB)

    def test_zero_weight_keeps_legacy_model_and_rng(self, monkeypatch):
        for key, value in {
            "TRANSFORMER_D_MODEL": 24,
            "TRANSFORMER_NHEAD": 4,
            "TRANSFORMER_LAYERS": 1,
            "TRANSFORMER_DIM_FEEDFORWARD": 48,
        }.items():
            monkeypatch.setattr(model, key, value)
        dim = model._compute_rnn_input_dim(model.N_BINS_CQT)
        for release in (False, True):
            torch.manual_seed(17)
            base = model.GuitarTabCRNN(dim, release_head_enabled=release).eval()
            base_rng = torch.get_rng_state().clone()
            torch.manual_seed(17)
            extended = model.GuitarTabCRNN(
                dim, release_head_enabled=release, attack_head_enabled=True
            ).eval()
            assert torch.equal(base_rng, torch.get_rng_state())
            for key, value in base.state_dict().items():
                torch.testing.assert_close(
                    value, extended.state_dict()[key], rtol=0, atol=0
                )
            x = torch.zeros(1, 168, 8)
            original, outputs = base(x), extended(x)
            assert len(outputs) == len(original) + 1
            for before, after in zip(original, outputs):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
            assert outputs[-1].shape == (1, 8, 6, 20)
            outputs[-1].sum().backward()
            assert extended.attack_fc.weight.grad.abs().sum() > 0
            assert next(extended.transformer.parameters()).grad.abs().sum() > 0

    def test_checkpoint_roundtrip_and_conflicts(self, monkeypatch, tmp_path):
        module = self.module(monkeypatch)
        checkpoint = {
            "hyper_parameters": dict(module.hparams),
            "state_dict": module.crnn.state_dict(),
        }
        module.on_save_checkpoint(checkpoint)
        assert checkpoint_attack_enabled(checkpoint)
        module.on_load_checkpoint(checkpoint)
        module.crnn.attack_head_enabled = True
        path = tmp_path / "attack.ckpt"
        torch.save(checkpoint, path)
        load_checkpoint_state(
            module.crnn,
            path,
            expected_attack_head=True,
            expected_auxiliary_role="note_start",
        )
        with pytest.raises(ValueError, match="attack head"):
            load_checkpoint_state(module.crnn, path)
        for change in [
            {"attack_head_enabled": False},
            {"attack_head_enabled": 1},
            {"attack_target_contract": "wrong"},
            {"attack_loss_contract": "wrong"},
            {"attack_head_shape": [6, 22]},
            {"attack_loss_weight": 0.5},
            {"attack_positive_weight": 8},
        ]:
            with pytest.raises(ValueError):
                module.on_load_checkpoint({**checkpoint, **change})
        with pytest.raises(ValueError):
            module.on_load_checkpoint({})

    def test_attack_metrics_and_malformed_batch(self, attack_dataset, monkeypatch):
        module = self.module(monkeypatch)
        logged = {}
        monkeypatch.setattr(
            module,
            "log",
            lambda name, value, **kw: logged.update({name: float(value.detach())}),
        )
        batch = tuple(t.unsqueeze(0) for t in self.dataset(attack_dataset)[0])
        module.on_validation_epoch_start()
        module.validation_step(batch, 0)
        module.on_validation_epoch_end()
        assert logged["val_f1_note_attack_1frame"] == pytest.approx(8 / 484)
        module.on_validation_epoch_start()
        assert module.attack_counts.sum() == 0
        for bad in [
            batch[:-1],
            (*batch[:-1], torch.zeros(1, 3, 6, 20)),
            (*batch[:-1], torch.full_like(batch[-1], float("nan"))),
        ]:
            with pytest.raises(ValueError):
                module.training_step(bad, 0)
        with torch.no_grad():
            module.crnn.attack.fill_(float("nan"))
        with pytest.raises(ValueError, match="finite"):
            module.validation_step(batch, 0)

    @pytest.mark.parametrize(
        "weight,positive",
        [
            (-1, 1),
            (True, 1),
            (float("nan"), 1),
            (1, None),
            (1, 0),
            (1, True),
            (1, float("inf")),
            (0, 1),
        ],
    )
    def test_invalid_attack_policy(self, weight, positive):
        with pytest.raises(ValueError):
            validate_attack_policy(weight, positive)

    def test_all_negative_windows_retain_supervision(self):
        logits = torch.zeros(1, 2, 6, 20, requires_grad=True)
        loss = note_attack_loss(logits, torch.zeros_like(logits), positive_weight=7)
        loss.backward()
        assert torch.all(logits.grad > 0)

    def test_attack_and_release_heads_coexist(self, attack_dataset, monkeypatch):
        dataset = self.dataset(attack_dataset, include_release_targets=True)
        module = self.module(
            monkeypatch, release_loss_weight=0.25, release_positive_weight=7
        )
        batch = tuple(t.unsqueeze(0) for t in dataset[0])
        assert len(batch) == 5
        loss = module.training_step(batch, 0)
        loss.backward()
        assert module.crnn.release.grad.abs().sum() > 0
        assert module.crnn.attack.grad.abs().sum() > 0
        assert module.crnn.fret.grad.abs().sum() > 0
        module.on_validation_epoch_start()
        module.validation_step(batch, 0)
        assert module.release_counts.sum() > 0
        assert module.attack_counts.sum() > 0

    def test_attack_metric_persisted(self, tmp_path):
        from types import SimpleNamespace
        from scripts.train_crnn import TelemetryTrackerCallback
        from src.training.run_manifest import RunManifest

        manifest = RunManifest(
            run_id="fixture",
            dataset_path="fixture",
            dataset_sha256="fixture",
            splits={},
            split_hashes={},
        )
        path = tmp_path / "run.json"
        callback = TelemetryTrackerCallback(manifest, path)
        callback.on_validation_end(
            SimpleNamespace(
                sanity_checking=False,
                current_epoch=0,
                callback_metrics={"val_f1_note_attack_1frame": torch.tensor(0.25)},
            ),
            None,
        )
        assert (
            json.loads(path.read_text())["epoch_history"][0][
                "val_f1_note_attack_1frame"
            ]
            == 0.25
        )
